#pragma once

#include <deep_gemm/layout/mega_mhc.cuh>
#include <deep_gemm/ptx/ld_st.cuh>

namespace deep_gemm::sched::mega_mhc {

using namespace layout::mega_mhc;

// Zeroed by the host before every launch that uses the dynamic task queue
CUTLASS_DEVICE uint32_t* get_task_counter_ptr(uint32_t* barriers) {
    return barriers + kSplitBarrierTaskCounterOffset / sizeof(uint32_t);
}

// Zero-initialized counters require cooperative launches and ordered reuse.
// After local registration, zero means all readers have registered and all splits have arrived.
template <uint32_t kBarrierIndex, uint32_t kTokensPerTask, uint32_t kTasksPerCTA = kNumWarpsPerWG>
struct SplitBarrier {
    DG_STATIC_ASSERT(kBarrierIndex < kNumSplitBarriers, "Invalid split barrier index");

    static CUTLASS_DEVICE uint32_t* get_ptr(uint32_t* barriers, const uint32_t m_block_idx) {
        return barriers + (kBarrierIndex * kNumMaxMBlocks + m_block_idx) * (kSplitBarrierLineBytes / sizeof(uint32_t));
    }

    template <uint32_t kNumSplits, uint32_t kNumSMs>
    static CUTLASS_DEVICE void prepare(uint32_t* barriers, const uint32_t num_tokens,
                                     const uint32_t num_partitions = 1) {
        // Groups of warp tasks (or one cooperative Mix WG task) are assigned round-robin to CTAs.
        const uint32_t num_task_groups_per_m_block = BLOCK_M / kTokensPerTask * num_partitions / kTasksPerCTA;
        const uint32_t num_task_groups = math::ceil_div(math::ceil_div(num_tokens, kTokensPerTask) * num_partitions, kTasksPerCTA);
        const uint32_t first_idx = blockIdx.x + threadIdx.x * kNumSMs;

        // One initializer per m-block; RMW preserves registrations and arrivals that raced ahead.
        for (uint32_t m_block_idx = first_idx; m_block_idx < math::ceil_div(num_tokens, BLOCK_M);
             m_block_idx += kNumSMs * kNumThreads) {
            const uint32_t num_readers = cute::min(kNumSMs, cute::min(num_task_groups_per_m_block,
                num_task_groups - m_block_idx * num_task_groups_per_m_block));
            ptx::atomic_add(get_ptr(barriers, m_block_idx), 0u - kNumSplits - num_readers);
        }

        // Register only the first task group this CTA owns in each m-block.
        for (uint32_t task_group_idx = first_idx; task_group_idx < num_task_groups; task_group_idx += kNumSMs * kNumThreads) {
            if (task_group_idx % num_task_groups_per_m_block < kNumSMs)
                ptx::atomic_add(get_ptr(barriers, task_group_idx / num_task_groups_per_m_block), 1u);
        }
    }

    static CUTLASS_DEVICE void arrive(uint32_t* barriers, const uint32_t m_block_idx) {
#if defined(__CUDA_ARCH__) and __CUDA_ARCH__ >= 1000
        ptx::red_async_inc_rel(get_ptr(barriers, m_block_idx));
#else
        ptx::red_add_rel(get_ptr(barriers, m_block_idx), 1u);
#endif
    }

    static CUTLASS_DEVICE void wait(uint32_t* barriers, const uint32_t m_block_idx) {
        const auto ptr = get_ptr(barriers, m_block_idx);
        while (ptx::ld_volatile(ptr) != 0)
            __nanosleep(128);
        ptx::ld_acq(ptr);
    }
};

// Norm waits for materialized X1 and its statistics
using Norm = SplitBarrier<0, kNumTokensPerNormTask>;
using Mix = SplitBarrier<1, 1>;
// SM90 decode assigns one whole warpgroup, hence one CTA reader, per token.
using CooperativeMix = SplitBarrier<1, 1, 1>;

// In-CTA Norm waits in the producing CTAs: prepare with `kNumWarpsPerWG * kNumSplits` partitions,
// so that each grid-stride producer task is one reader task group
using InCTANorm = SplitBarrier<0, BLOCK_M>;

} // namespace deep_gemm::sched::mega_mhc
