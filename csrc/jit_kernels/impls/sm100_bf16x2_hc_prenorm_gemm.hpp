#pragma once

#include <cstdio>
#include <format>
#include <torch/torch.h>

#include "../../runtime/jit.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "../heuristics/sm100.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

static constexpr int get_bf16x2_hc_prenorm_num_leaves(const int& k) {
    constexpr int block_k = 64;
    const int num_k_blocks = k / block_k;
    for (int cand : {64, 16, 4, 1}) {
        if (num_k_blocks % cand == 0)
            return cand;
    }
    return 1;
}

static void sm100_bf16x2_hc_prenorm_gemm(const torch::Tensor& a,
                                         const torch::Tensor& b,
                                         const torch::Tensor& d,
                                         const torch::Tensor& sqr_sum,
                                         const int& m, const int& n, const int& k,
                                         const int& num_splits) {
    const int block_m = deep_jit::get_env<int>("DG_HC_PRENORM_BLOCK_M", m <= 128 ? 64 : 128);
    DG_HOST_ASSERT(block_m == 64 or block_m == 128);
    constexpr int block_k = 64;
    constexpr int num_mma_threads = 128;
    constexpr int num_cast_and_reduce_threads = 128;
    constexpr int num_cast_stages = 4;

    const int block_n = align(n, 16);
    DG_HOST_ASSERT(n <= block_n);
    DG_HOST_ASSERT(n <= 32 and n % 8 == 0);
    DG_HOST_ASSERT(k % block_k == 0);

    const int num_leaves = get_bf16x2_hc_prenorm_num_leaves(k);
    DG_HOST_ASSERT(num_splits == 1 or num_splits == 4 or num_splits == 16 or num_splits == 64);
    DG_HOST_ASSERT(num_leaves % num_splits == 0);
    const int leaves_per_split = num_leaves / num_splits;
    const int num_accum_stages = leaves_per_split == 1 ? 1 : 2;
    const int num_epilogue_threads = leaves_per_split == 1 ? 0 : 128;

    const auto swizzle_cd_mode = get_swizzle_mode(block_n, sizeof(float));
    const auto tensor_map_a = make_tma_a_desc(cute::UMMA::Major::K, a, m, k,
                                              block_m, block_k,
                                              static_cast<int>(a.stride(get_non_contiguous_dim(cute::UMMA::Major::K))), 1,
                                              get_swizzle_mode(block_k, a.element_size()));
    // Load B as full FP32 (allow_tf32=false) so the kernel splits each weight into BF16 high + residual halves.
    const auto tensor_map_b = make_tma_b_desc(cute::UMMA::Major::K, b, n, k,
                                              block_n, block_k,
                                              static_cast<int>(b.stride(get_non_contiguous_dim(cute::UMMA::Major::K))), 1,
                                              get_swizzle_mode(block_k, b.element_size()), 0,
                                              false);
    const auto tensor_map_d = num_splits == 1 ? make_tma_cd_desc(d, m, n,
                                                                 block_m, block_n,
                                                                 static_cast<int>(d.stride(-2)), 1,
                                                                 swizzle_cd_mode)
                                              : make_tma_3d_desc(d, n, m, num_splits,
                                                                 block_n, block_m, 1,
                                                                 static_cast<int>(d.stride(-2)),
                                                                 static_cast<int>(d.stride(-3)),
                                                                 swizzle_cd_mode);

    int num_stages = 12, smem_size = 0;
    while (num_stages > 0) {
        const int smem_a_per_stage = block_m * block_k * static_cast<int>(sizeof(nv_bfloat16));
        const int smem_b_fp32_per_stage = block_n * block_k * static_cast<int>(sizeof(float));
        const int smem_b_bf16 = num_cast_stages * (2 * block_n) * block_k * static_cast<int>(sizeof(nv_bfloat16));
        const int smem_cd = block_m * swizzle_cd_mode;
        const int smem_barriers = (num_stages * 3 + num_cast_stages * 2 + num_accum_stages * 2) * 8;
        const int smem_tmem_ptr = 4;
        smem_size = (smem_a_per_stage + smem_b_fp32_per_stage) * num_stages +
                    smem_b_bf16 + smem_cd + smem_barriers + smem_tmem_ptr;

        if (smem_size <= SM100ArchSpec::smem_capacity)
            break;
        -- num_stages;
    }
    DG_HOST_ASSERT(num_stages >= num_cast_stages);

    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS")) {
        printf("M: %d, N: %d, K: %d -> "
               "block M: %d, block N: %d, block K: %d, split K: %d, leaves: %d, "
               "stages: %d, shared memory: %d, swizzle CD: %d\n",
               m, n, k, block_m, block_n, block_k, num_splits, num_leaves,
               num_stages, smem_size, swizzle_cd_mode);
    }

    const auto kernel = jit->compile("sm100_bf16x2_hc_prenorm_gemm", std::format(R"(
#include <deep_gemm/impls/sm100_bf16x2_hc_prenorm_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_bf16x2_hc_prenorm_gemm_impl<
        {}, {},
        {}, {}, {},
        {}, {},
        {},
        {}, {},
        {}, {}, {}
    >);
}};
)",
        n, k,
        block_m, block_n, block_k,
        num_splits, num_leaves,
        swizzle_cd_mode,
        num_stages, num_cast_stages,
        num_mma_threads, num_cast_and_reduce_threads, num_epilogue_threads));

    jit->launch(
        kernel, {
            .num_smem_bytes = smem_size,
            .grid_dim = dim3(num_splits * ceil_div(m, block_m), 1, 1),
            .block_dim = dim3(num_mma_threads + num_cast_and_reduce_threads + num_epilogue_threads, 1, 1),
        },
        m, tensor_map_a, tensor_map_b, tensor_map_d, sqr_sum.data_ptr<float>()
    );
}

} // namespace deep_gemm
