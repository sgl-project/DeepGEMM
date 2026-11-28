#pragma once

#include <cutlass/arch/barrier.h>

#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

namespace deep_gemm::comm {

// 300s timeout, at 2 GHz
constexpr int64_t kNumTimeoutCycles = 300ll * 2000000000ll;

// Spin until `pred()` holds; on timeout, `print_timeout()` runs before the assertion
template <typename pred_t, typename print_timeout_t>
CUTLASS_DEVICE void wait_until(const pred_t& pred, const print_timeout_t& print_timeout) {
    const auto start_clock = clock64();
    while (not pred()) {
        if (clock64() - start_clock >= kNumTimeoutCycles) {
            print_timeout();
            DG_DEVICE_ASSERT(false and "Timeout");
        }
    }
}

CUTLASS_DEVICE void cluster_sync_with_relaxed_arrive() {
    // Perform cluster_sync with `barrier.cluster.arrive.relaxed`
    // This is slightly faster than `cute::cluster_sync` but has weaker memory ordering guarantee
    cute::cluster_arrive_relaxed();
    cute::cluster_wait();
}

template <uint32_t kNumSMs, uint32_t kGridSyncIndex = 0, typename workspace_t, typename sync_scope_t>
CUTLASS_DEVICE void grid_sync(const workspace_t& workspace,
                              const uint32_t& sm_idx, const uint32_t& thread_idx,
                              const sync_scope_t& sync_scope) {
    // NOTES: the implementation idea is from `cooperative_groups::this_grid().sync()`
    static constexpr uint32_t kFinishSumTag = 0x80000000u;
    sync_scope();
    if (thread_idx == 0) {
        const auto count_ptr = workspace.template get_grid_sync_count_ptr<kGridSyncIndex>();
        const auto old_value = ptx::atomic_add_rel(
            count_ptr, sm_idx == 0 ? (kFinishSumTag - (kNumSMs - 1)) : 1);
        uint32_t new_value;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000) && \
        !(defined(DG_NVLINK_BARRIER_VERBOSE_TIMEOUT) && DG_NVLINK_BARRIER_VERBOSE_TIMEOUT)
        do {
            new_value = ptx::ld_acq(count_ptr);
        } while (((new_value ^ old_value) & kFinishSumTag) == 0);
#else
        const auto start_clock = clock64();
        do {
            new_value = ptx::ld_acq(count_ptr);
            if (clock64() - start_clock >= kNumTimeoutCycles) {
                printf("DeepGEMM grid sync timeout: sm=%u, thread=%u, grid_sync_idx=%u, old=%u, current=%u, expected_tag=%u\n",
                       sm_idx, thread_idx, kGridSyncIndex, old_value, new_value, old_value ^ kFinishSumTag);
                DG_DEVICE_ASSERT(false and "Grid sync timeout");
            }
        } while (((new_value ^ old_value) & kFinishSumTag) == 0);
#endif
    }
    sync_scope();
}

template <uint32_t kNumRanks, uint32_t kNumSMs, uint32_t kNumThreads, uint32_t kGridSyncIndex, uint32_t kTag,
          typename workspace_t, typename sync_scope_t>
CUTLASS_DEVICE void nvlink_barrier(const workspace_t& workspace,
                                   const layout::SymBuffer<kNumRanks>& sym_buffer,
                                   const uint32_t& sm_idx, const uint32_t& thread_idx,
                                   const sync_scope_t& sync_scope,
                                   const bool& sync_prologue = true,
                                   const bool& sync_epilogue = true,
                                   const uint32_t* known_counter = nullptr) {
    DG_STATIC_ASSERT(kNumRanks <= kNumThreads, "Insufficient threads");

    // A one-rank group has no peer to signal: the barrier is its grid sync (same ordering among the local SMs)
    if constexpr (kNumRanks == 1) {
        if (sync_prologue or sync_epilogue)
            grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);
        return;
    }

    // Grid sync before NVLink signaling
    if (sync_prologue)
        grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);

    // `known_counter` is thread 0's copy of the barrier counter as of this barrier, read before SM 0 can advance it.
    // With it, every SM waits on the signal word itself and the trailing grid sync is skipped.
    // NOTES: the signal word must keep its target until every SM has read it, so the next NVLink barrier of the
    // kernel must begin with a grid sync (`sync_prologue`)
    const bool wait_on_all_sms = known_counter != nullptr and sync_epilogue;

    // NVLink cross-rank barrier, only SM 0 signals
    if (sm_idx == 0 or (wait_on_all_sms and thread_idx == 0)) {
        const auto counter_ptr = workspace.get_nvl_barrier_counter_ptr();
        const auto status = (sm_idx == 0 ? *counter_ptr : *known_counter) & 3;
        const auto signal_phase = status & 1, signal_sign = status >> 1;
        const auto signal_ptr = workspace.get_nvl_barrier_signal_ptr(signal_phase);

        // Send signals to remote ranks
        if (sm_idx == 0) {
            if (thread_idx < kNumRanks)
                ptx::red_add_rel_sys(sym_buffer.map(signal_ptr, thread_idx), signal_sign ? -1 : 1);
            sync_scope();
        }

        // Update status and wait arrival
        if (thread_idx == 0) {
            if (sm_idx == 0) {
                DG_DEVICE_ASSERT(known_counter == nullptr or ((*known_counter ^ status) & 3) == 0);
                ptx::red_add(counter_ptr, 1);
            }
            const int target = signal_sign ? 0 : static_cast<int>(kNumRanks);
            const auto start_clock = clock64();
            // SM90 traps after the wait loop: with a `trap;` inside the loop body ptxas allocates the registers of the region
            // containing the loop against the kernel's launch bound and ignores that region's `setmaxnreg.inc`
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000) && \
      !(defined(DG_NVLINK_BARRIER_VERBOSE_TIMEOUT) && DG_NVLINK_BARRIER_VERBOSE_TIMEOUT))
            while (ptx::ld_acq_sys(signal_ptr) != target) {
                if (clock64() - start_clock >= kNumTimeoutCycles) {
                    printf("DeepGEMM NVLink barrier timeout: rank=%d, sm=%u, counter=%d, signal=%d, target=%d, phase=%d, sign=%d, tag=%d\n",
                           sym_buffer.rank_idx, sm_idx, *counter_ptr, ptx::ld_acq_sys(signal_ptr), target, signal_phase, signal_sign, kTag);
                    DG_DEVICE_ASSERT(false and "NVLink barrier timeout");
                }
            }
#else
            bool timed_out = false;
            while (ptx::ld_acq_sys(signal_ptr) != target) {
                if (clock64() - start_clock >= kNumTimeoutCycles) {
                    timed_out = true;
                    break;
                }
            }
            DG_TRAP_ONLY_DEVICE_ASSERT(not timed_out);
#endif
        }
        if (not sync_epilogue)
            sync_scope();
    }

    // Grid sync after NVLink completion
    if (wait_on_all_sms)
        sync_scope();
    else if (sync_epilogue)
        grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);
}

} // namespace deep_gemm::comm
