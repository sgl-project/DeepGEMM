#pragma once

#include <cstdint>
#include <cutlass/detail/helper_macros.hpp>

namespace deep_gemm::sched {

template <uint32_t Depth>
struct FixedWindows {
    static_assert(Depth == 9 or Depth == 7);
    uint32_t slot = 0, phase = 0;

    CUTLASS_HOST_DEVICE void advance() {
        phases ^= 1u << slot;
        slot = slot + 1 == Depth ? 0 : slot + 1;
        phase = (phases >> slot) & 1u;
    }

    template <typename Run>
    CUTLASS_HOST_DEVICE void visit(bool linear1, bool paired, Run run) {
        constexpr auto linear1_plan = Depth == 7 ? pack(6, 6, 6, 6, 4) : pack(6, 6, 9, 7);
        constexpr auto linear2_plan = Depth == 7 ? pack(6, 6, 3, 5) : pack(6, 6, 8);
        const uint32_t total = linear1 ? 7168 / 256 : 5120 / 256;
        uint32_t windows = linear1 ? linear1_plan : linear2_plan;
        uint32_t begin = 0;
        do {
            const uint32_t end = paired ? begin + (windows & 15u) : total;
            const uint32_t start_slot = slot, start_phase = phase;
            bool replay = false;
            do {
                run(begin, end, replay, end == total);
                if (not paired)
                    return;
                if (not replay) {
                    slot = start_slot;
                    phase = start_phase ^ 1u;
                }
                replay = not replay;
            } while (replay);
            begin = end;
            windows >>= 4;
        } while (windows != 0);
    }

private:
    uint32_t phases = 0;

    CUTLASS_HOST_DEVICE static constexpr uint32_t pack(uint32_t first, uint32_t second, uint32_t third,
                                                       uint32_t fourth = 0, uint32_t fifth = 0) {
        return first | (second << 4) | (third << 8) | (fourth << 12) | (fifth << 16);
    }
};

}
