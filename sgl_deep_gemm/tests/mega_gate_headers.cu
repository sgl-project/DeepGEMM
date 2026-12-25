// Compile with both sm_90a/sm_100a and with MEGA_GATE_SM100_FIRST defined/undefined.
#include <deep_gemm/common/utils.cuh>
#ifdef MEGA_GATE_SM100_FIRST
#include <deep_gemm/epilogue/sm100_mega_gate.cuh>
#include <deep_gemm/epilogue/mega_gate.cuh>
#else
#include <deep_gemm/epilogue/mega_gate.cuh>
#include <deep_gemm/epilogue/sm100_mega_gate.cuh>
#endif

__global__ void mega_gate_header_compile(const float* input, int* ids, float* weights) {
    namespace gate = deep_gemm::epilogue::mega_gate;
    const auto lane = threadIdx.x % 32;
    float scores[4], values[4];
    for (int i = 0; i < 4; ++i)
        scores[i] = values[i] = input[lane * 4 + i];
    int selected = -1;
    gate::select_warp_topk<1, 4>(scores, selected);
    ids[lane] = selected;
    weights[lane] = gate::select_warp_expert_value<1>(values, selected);
    gate::select_warp_topk<1, 4>(values, 0, selected);
    ids[32 + lane] = selected;
}
