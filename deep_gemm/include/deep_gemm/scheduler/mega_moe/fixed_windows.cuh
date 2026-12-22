#pragma once

#include <cstdint>
#include <cutlass/detail/helper_macros.hpp>

namespace deep_gemm::sched {

struct ExpertScaleSlots {
    CUTLASS_HOST_DEVICE static constexpr uint32_t k96(uint32_t pair) {
        return pair & 1u;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t k64(uint32_t block, uint32_t chunk) {
        return chunk == 3u ? 3u + (block & 1u) : chunk;
    }
};

template <uint32_t Depth>
struct FixedWindows {
    static_assert(Depth == 9 or Depth == 7 or Depth == 5);
    static constexpr uint32_t kActStages = Depth;
    static constexpr uint32_t kWeightStages = Depth == 5 ? 6 : Depth;
    static constexpr uint32_t kMaxStages = Depth == 5 ? 9 : Depth;
    static constexpr uint32_t kTransitionStages = 2;
    uint32_t slot = 0, phase = 0, weight = 0;
    uint32_t shift = 0;

    CUTLASS_HOST_DEVICE uint32_t act_depth() const {
        return kActStages + 2u * shift;
    }

    CUTLASS_HOST_DEVICE uint32_t weight_depth() const {
        return shift == 0 ? kWeightStages : act_depth();
    }

    CUTLASS_HOST_DEVICE uint32_t weight_slot() const {
        return kMaxStages - weight_depth() + weight;
    }

    template <typename Wait>
    CUTLASS_HOST_DEVICE void prepare(uint32_t rows, Wait wait, bool load_weights = false, uint32_t first_rows = 0) {
        static_assert(Depth == 5);
        const uint32_t next_shift = rows > 128u ? 0u : rows > 64u ? 1u : 2u;
        if (next_shift == shift)
            return;
        const auto depth = act_depth();
        const auto active = (1u << depth) - 1u;
        constexpr auto first_common_weight = kMaxStages - kWeightStages;
        const auto next_weight = weight_slot() < first_common_weight or weight_slot() + kTransitionStages > kMaxStages ?
                                 first_common_weight : weight_slot();
        const auto act_span = kTransitionStages << (shift > next_shift ? shift - next_shift : 0u);
        constexpr auto tail_length = kWeightStages - kTransitionStages - 1u;
        const auto tail = ((1u << tail_length) - 1u) << (slot + depth - tail_length);
        const auto safe = (tail | (tail >> depth)) & active;
        const auto prefix = (1u << kTransitionStages) - 1u;
        auto early = load_weights ? active ^ safe : (1u << act_span) - 1u;
        auto initial = load_weights ? early : (1u << (act_span / kTransitionStages)) - 1u;
        if (not load_weights and first_rows and first_rows <= 128u and next_shift < shift) {
            const auto data_stride = act_span / kTransitionStages;
            const auto scale_stride = next_shift == 0u ? 2u : 1u;
            initial = first_rows > (256u >> shift) ? 3u : 1u;
            early = initial | (initial << data_stride) | (1u << scale_stride);
        }
        deferred = active & ~(early | prefix);
        wait_before_second = active & early & ~(initial | prefix);
        wait_slots(active & initial & ~1u, wait);
        shift = next_shift;
        span = act_depth();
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
        if constexpr (Depth == 5) {
            static_assert(kTransitionStages == 2);
            if (deferred or wait_before_second) {
                issue_stage(begin ++);
                wait_slots(wait_before_second, wait);
                wait_before_second = 0;
                issue_stage(begin ++);
                wait_slots(deferred, wait);
                deferred = 0;
            }
        }
        #pragma unroll 1
        for (uint32_t block = begin; block < end; ++ block)
            issue_stage(block);
    }

    CUTLASS_HOST_DEVICE void advance() {
        phases ^= 1u << slot;
        slot = slot + 1 == (Depth == 5 ? span : act_depth()) ? 0 : slot + 1;
        phase = (phases >> slot) & 1u;
        if constexpr (Depth == 5)
            weight = weight + 1u == weight_depth() ? 0u : weight + 1u;
    }

    CUTLASS_HOST_DEVICE static constexpr bool load_leading(bool linear1, uint32_t begin, bool replay, bool full) {
        if constexpr (Depth == 5)
            return full ? first_tile(linear1, begin, replay) : replay;
        return not replay;
    }

    CUTLASS_HOST_DEVICE static constexpr bool first_tile(bool linear1, uint32_t begin, bool replay) {
        const bool reverse = Depth == 5 and (linear1 ? begin == 6 or begin == 18 : begin == 0 or begin == 12);
        return replay == reverse;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t intermediate_swaps(bool linear1) {
        return Depth == 5 ? (linear1 ? 4u : 3u) : 0u;
    }

    template <typename Run>
    CUTLASS_HOST_DEVICE void visit(bool linear1, bool paired, Run run, bool extra_act_slot = false) {
        const bool deep = Depth == 9 or (Depth == 5 and shift == 2);
        const auto linear1_plan = deep ? pack(6, 6, 9, 7) : pack(6, 6, 6, 6, 4);
        const auto linear2_plan = deep ? pack(6, 6, 8) : pack(6, 6, 3, 5);
        const uint32_t total = linear1 ? 7168 / 256 : 5120 / 256;
        uint32_t windows = linear1 ? linear1_plan : linear2_plan;
        uint32_t begin = 0;
        do {
            const uint32_t end = paired ? begin + (windows & 15u) : total;
            const uint32_t start_slot = slot, start_phase = phase;
            const uint32_t start_weight = weight;
            bool replay = false;
            do {
                span = extra_act_slot and not replay and end - begin == kWeightStages ? kWeightStages : act_depth();
                run(begin, end, replay, end == total);
                if (not paired)
                    return;
                if (not replay) {
                    if constexpr (Depth == 5) {
                        weight = start_weight;
                    } else {
                        slot = start_slot;
                        phase = start_phase ^ 1u;
                    }
                }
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
