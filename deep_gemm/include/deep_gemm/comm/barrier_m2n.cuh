#pragma once

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/mega_moe_m2n.cuh>

namespace deep_gemm::comm {

// All EG ranks complete a round only after every AG has published its input.
// An AG consumes this notification before publishing its next input on the
// same lane, so the next round cannot increment it before the reset.
template <uint32_t kNumEGRanks, uint32_t kNumSMs, uint32_t kGridSyncIndex,
          typename sync_scope_t>
CUTLASS_DEVICE void m2n_wait_for_eg(
    const layout::WorkspaceM2N& workspace, int* signal_ptr,
    const uint32_t& sm_idx, const uint32_t& thread_idx,
    const sync_scope_t& sync_scope) {
    if (sm_idx == 0 and thread_idx == 0) {
        constexpr int64_t kNumTimeoutCycles = 180ll * 2000000000ll;
        const auto start_clock = clock64();
        while (ptx::ld_acq_sys(signal_ptr) != static_cast<int>(kNumEGRanks)) {
            if (clock64() - start_clock >= kNumTimeoutCycles) {
                printf("DeepGEMM M2N notification timeout: signal=%d target=%u\n",
                       ptx::ld_acq_sys(signal_ptr), kNumEGRanks);
                DG_DEVICE_ASSERT(false and "M2N notification timeout");
            }
        }
        *signal_ptr = 0;
    }
    // Publish the leader's acquire to every consumer CTA.
    grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);
}

template <uint32_t kNumAGRanks, uint32_t kNumRanks, uint32_t kNumSMs,
          uint32_t kGridSyncIndex, typename sync_scope_t>
CUTLASS_DEVICE void m2n_notify_ag(
    const layout::WorkspaceM2N& workspace,
    const layout::SymBuffer<kNumRanks>& sym_buffer, int* signal_ptr,
    const uint32_t& sm_idx, const uint32_t& thread_idx,
    const sync_scope_t& sync_scope) {
    grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);
    if (sm_idx == 0 and thread_idx < kNumAGRanks)
        ptx::red_add_rel_sys(sym_buffer.map(signal_ptr, thread_idx), 1);
}

} // namespace deep_gemm::comm
