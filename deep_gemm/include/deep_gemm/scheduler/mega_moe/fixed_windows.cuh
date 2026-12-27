#pragma once

#include <cstdint>
#include <cutlass/detail/helper_macros.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm::sched {

struct ExpertScaleSlots {
    CUTLASS_HOST_DEVICE static constexpr uint32_t k96(uint32_t pair) {
        return pair & 1u;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t k64(uint32_t block, uint32_t chunk) {
        return chunk == 3u ? 3u + (block & 1u) : chunk;
    }
};

struct FixedWindows {
    static constexpr uint32_t kActStages = kMegaMoEExpertStages;
    static constexpr uint32_t kWeightStages = 6;
    static constexpr uint32_t kMaxStages = 9;
    static constexpr uint32_t kTransitionStages = 2;
    uint32_t slot = 0, phase = 0, weight = 0;
    uint32_t depth = kActStages;

    CUTLASS_HOST_DEVICE uint32_t weight_depth() const {
        return depth == kMaxStages ? kMaxStages : kWeightStages;
    }

    CUTLASS_HOST_DEVICE uint32_t act_offset(uint32_t stage, uint32_t stride) const {
        const auto pages = depth == kActStages ? 4u : depth == kMaxStages ? 1u : 3u;
        return stage * (stride / 4u) * pages;
    }

    CUTLASS_HOST_DEVICE uint32_t scale_offset(uint32_t stage, uint32_t stride) const {
        return (stage * stride) >> uint32_t(depth == kMaxStages);
    }

    CUTLASS_HOST_DEVICE uint32_t weight_slot() const {
        return kMaxStages - weight_depth() + weight;
    }

    template <typename Wait>
    CUTLASS_HOST_DEVICE void prepare(uint32_t rows, Wait wait, bool load_weights = false, uint32_t first_rows = 0) {
        const auto next_depth = rows > 192u ? kActStages : rows > 64u ? kWeightStages : kMaxStages;
        if (next_depth == depth)
            return;
        const auto active = (1u << depth) - 1u;
        constexpr auto first_common_weight = kMaxStages - kWeightStages;
        const auto next_weight = weight_slot() < first_common_weight or weight_slot() + kTransitionStages > kMaxStages ?
                                 first_common_weight : weight_slot();
        constexpr auto tail_length = kWeightStages - kTransitionStages - 1u;
        const auto tail = ((1u << tail_length) - 1u) << (slot + depth - tail_length);
        const auto safe = (tail | (tail >> depth)) & active;
        const auto prefix = (1u << kTransitionStages) - 1u;
        auto initial = load_weights ? active ^ safe : 1u;
        auto early = load_weights ? initial : prefix;
        if (not load_weights and depth == kMaxStages) {
            const auto pages = next_depth == kActStages ? 4u : 3u;
            const auto height = next_depth == kActStages and first_rows ? first_rows : rows;
            initial = (1u << math::constexpr_ceil_div(height, 64u)) - 1u;
            early = initial | (initial << pages) | (1u << 2u);
        } else if (not load_weights and depth == kWeightStages and next_depth == kActStages and (not first_rows or first_rows > 128u)) {
            initial = 3u;
            early = 7u;
        }
        deferred = active & ~(early | prefix);
        wait_before_second = active & early & ~(initial | prefix);
        wait_slots(active & initial & ~1u, wait);
        depth = next_depth;
        slot = 0;
        weight = weight_depth() + next_weight - kMaxStages;
        phase = (phases >> slot) & 1u;
    }

    template <typename Issue, typename Wait>
    CUTLASS_HOST_DEVICE void load(uint32_t begin, uint32_t end, Issue issue, Wait wait) {
        const auto issue_stage = [&](uint32_t block) {
            wait(slot, phase ^ 1u);
            issue(block);
            advance();
        };
        static_assert(kTransitionStages == 2);
        if (deferred or wait_before_second) {
            issue_stage(begin ++);
            wait_slots(wait_before_second, wait);
            wait_before_second = 0;
            issue_stage(begin ++);
            wait_slots(deferred, wait);
            deferred = 0;
        }
        #pragma unroll 1
        for (uint32_t block = begin; block < end; ++ block)
            issue_stage(block);
    }

    CUTLASS_HOST_DEVICE void advance() {
        phases ^= 1u << slot;
        slot = slot + 1 == span ? 0 : slot + 1;
        phase = (phases >> slot) & 1u;
        weight = weight + 1u == weight_depth() ? 0u : weight + 1u;
    }

    template <typename Run>
    CUTLASS_HOST_DEVICE void visit(bool linear1, bool paired, Run run, bool extra_act_slot = false) {
        const uint32_t total = linear1 ? 7168 / 256 : 5120 / 256;
        uint32_t windows = linear1 ? pack(6, 6, 6, 6, 4) : pack(6, 6, 3, 5);
        uint32_t begin = 0;
        do {
            const uint32_t end = paired ? begin + (windows & 15u) : total;
            const uint32_t start_weight = weight;
            bool replay = false;
            do {
                span = extra_act_slot and not replay and end - begin == kWeightStages ? kWeightStages : depth;
                run(begin, end, replay, end == total);
                if (not paired)
                    return;
                if (not replay)
                    weight = start_weight;
                replay = not replay;
            } while (replay);
            begin = end;
            windows >>= 4;
        } while (windows != 0);
    }

private:
    uint32_t phases = 0;
    uint32_t deferred = 0;
    uint32_t wait_before_second = 0;
    uint32_t span = kActStages;

    template <typename Wait>
    CUTLASS_HOST_DEVICE void wait_slots(uint32_t mask, Wait wait) const {
        while (mask) {
#if defined(__CUDA_ARCH__)
            const auto stage = __ffs(mask) - 1u;
#else
            const auto stage = static_cast<uint32_t>(__builtin_ctz(mask));
#endif
            wait(stage, ((phases >> stage) & 1u) ^ 1u);
            mask &= mask - 1u;
        }
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t pack(uint32_t first, uint32_t second, uint32_t third,
                                                       uint32_t fourth = 0, uint32_t fifth = 0) {
        return first | (second << 4) | (third << 8) | (fourth << 12) | (fifth << 16);
    }
};

}
