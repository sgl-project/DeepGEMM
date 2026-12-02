#pragma once

#include <cstdio>
#include <format>

#include <deep_gemm/layout/sm90_mega_mhc.cuh>

#include "../../runtime/jit.hpp"
#include "../heuristics/sm90.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

namespace mhc_layout = layout::mega_mhc;

static uint32_t get_num_sm90_splits(const uint32_t num_m_blocks, const uint32_t hidden,
                                    const uint32_t num_sms, const bool use_decode_mix) {
    if (heuristics_runtime->get_deterministic_algorithms())
        return mhc_layout::kDefaultNumSplits;
    const uint32_t num_k_blocks = hidden / mhc_layout::BLOCK_K;
    const uint32_t split_cap = use_decode_mix ? mhc_layout::kNumMaxSM90Splits : mhc_layout::kNumMaxSplits;
    const uint32_t max_num_splits = cute::min(split_cap, cute::max(4u, num_sms / num_m_blocks));
    return math::ceil_div(num_k_blocks, math::ceil_div(num_k_blocks, max_num_splits));
}

static uint32_t get_sm90_norm_partitions(const uint32_t hidden, const uint32_t num_tokens,
                                        const uint32_t num_splits, const uint32_t num_sms,
                                        const bool store_fp8, const bool swizzled_primary_sf) {
    const uint32_t packs = hidden / mhc_layout::kHiddenPerNormPack;
    const uint32_t pairs = swizzled_primary_sf ? math::ceil_div(num_tokens, 128u) * 64 : math::ceil_div(num_tokens, 2u);
    if (store_fp8) {
        if (num_splits <= mhc_layout::kDefaultNumSplits and packs % 4 == 0) {
            if (pairs * (packs / 2) * 4 <= num_sms * 12 * 13)
                return packs / 2;
            if (pairs * (packs / 4) * 4 <= num_sms * 12 * 13)
                return packs / 4;
        }
        return num_splits > mhc_layout::kDefaultNumSplits and packs > 8 ? packs / 2 : 2;
    }
    return cute::max(math::ceil_div(packs, cute::max(1u, pairs * packs / (num_sms * 4))), 2u);
}

static void sm90_mega_mhc(
    const torch::Tensor& x, const torch::Tensor& residual,
    const torch::Tensor& post_mix, const torch::Tensor& comb_res_mix,
    const torch::Tensor& shifted_prev_mix, const torch::Tensor& fn,
    const torch::Tensor& mix_scales, const torch::Tensor& mix_bases,
    const float& hc_norm_eps, const float& hc_pre_eps, const float& hc_post_scale,
    const float& sinkhorn_eps, const int& num_sinkhorn_iters,
    const torch::Tensor& rmsnorm_weight, const float& rmsnorm_eps,
    const torch::Tensor& new_residual,
    const torch::Tensor& new_prev_mix, const torch::Tensor& new_post_mix,
    const torch::Tensor& new_comb_res_mix, const torch::Tensor& y_bf16,
    const bool& store_bf16,
    const torch::Tensor& scratch,
    const torch::Tensor& split_barriers,
    const std::optional<torch::Tensor>& y_fp8,
    const std::optional<torch::Tensor>& y_primary_sf,
    const std::optional<torch::Tensor>& y_shared_sf,
    const int& shared_sf_block_m, const float& rmsnorm_scale,
    const int& num_tokens, const int& hidden, const int& num_splits, const int& num_sms) {

    const auto make_hidden_tma_desc = [&](const torch::Tensor& tensor) {
        return make_tma_2d_desc(tensor, hidden, num_tokens, mhc_layout::BLOCK_K, mhc_layout::BLOCK_M,
                                static_cast<int>(tensor.stride(0)), mhc_layout::kSwizzleMode);
    };
    const auto make_residual_tma_desc = [&](const torch::Tensor& tensor) {
        return make_tma_3d_desc(
            tensor, hidden, num_tokens, mhc_layout::kNumRoutes,
            mhc_layout::BLOCK_K, mhc_layout::BLOCK_M, mhc_layout::kNumRoutes,
            static_cast<int>(tensor.stride(0)), static_cast<int>(tensor.stride(1)), mhc_layout::kSwizzleMode);
    };
    const auto make_coeff_tma_desc = [&](const torch::Tensor& tensor, const int channels, const int swizzle_mode) {
        return make_tma_2d_desc(
            tensor, channels, num_tokens, channels, mhc_layout::BLOCK_M,
            static_cast<int>(tensor.stride(0)), swizzle_mode);
    };

    const auto smem_size = static_cast<int>(sizeof(layout::sm90_mega_mhc::SharedStorage));
    DG_HOST_ASSERT(smem_size <= SM90ArchSpec::smem_capacity);

    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS")) {
        printf("Mega shifted mHC: T=%d, H=%d, splits=%d, IO/Fn/A stages=%u/%u/%u, "
               "threads=%u, shared memory=%d\n",
               num_tokens, hidden, num_splits,
               layout::sm90_mega_mhc::kNumIOStages, mhc_layout::kNumFnStages, mhc_layout::kNumAStages,
               mhc_layout::kNumThreads, smem_size);
    }

    // Tensor maps use fastest-moving dimensions first. Residual and Fn expose
    // the HC route as a third dimension without materializing transposed views.
    const auto tensor_map_residual = make_residual_tma_desc(residual);
    const auto tensor_map_x = make_hidden_tma_desc(x);
    const auto tensor_map_fn = make_tma_3d_desc(
        fn,
        hidden, mhc_layout::kNumHCOutputs, mhc_layout::kNumRoutes,
        mhc_layout::BLOCK_K, mhc_layout::kNumHCOutputs, mhc_layout::kNumRoutes,
        static_cast<int>(fn.stride(0)), hidden,
        mhc_layout::kSwizzleMode, 0, true);
    const auto tensor_map_post_mix = make_coeff_tma_desc(post_mix, mhc_layout::kNumRoutes, 0);
    const auto tensor_map_comb_res_mix = make_coeff_tma_desc(
        comb_res_mix, mhc_layout::kNumRoutes * mhc_layout::kNumRoutes, mhc_layout::kSwizzleMode / 2);
    const auto tensor_map_shifted_prev_mix = make_coeff_tma_desc(
        shifted_prev_mix, mhc_layout::kNumRoutes, 0);
    const auto tensor_map_new_residual = make_residual_tma_desc(new_residual);
    const auto tensor_map_y_bf16 = make_hidden_tma_desc(y_bf16);

    const mhc_layout::MixArgs mix_args = {
        .scales = mix_scales.data_ptr<float>(),
        .bases = mix_bases.data_ptr<float>(),
        .new_prev_mix = new_prev_mix.data_ptr<float>(),
        .new_post_mix = new_post_mix.data_ptr<float>(),
        .new_comb_res_mix = new_comb_res_mix.data_ptr<float>(),
        .hc_norm_eps = hc_norm_eps,
        .hc_pre_eps = hc_pre_eps,
        .hc_post_scale = hc_post_scale,
        .sinkhorn_eps = sinkhorn_eps,
        .num_sinkhorn_iters = static_cast<uint32_t>(num_sinkhorn_iters),
    };
    const mhc_layout::NormArgs norm_args = {
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .weight = reinterpret_cast<const nv_bfloat16*>(rmsnorm_weight.data_ptr()),
        .eps = rmsnorm_eps,
        .scale = rmsnorm_scale,
        .x1 = y_bf16.data_ptr(),
        .y_bf16 = reinterpret_cast<nv_bfloat16*>(y_bf16.data_ptr()),
        .y_fp8 = y_fp8.has_value() ? reinterpret_cast<__nv_fp8_e4m3*>(y_fp8->data_ptr()) : nullptr,
        .y_primary_sf = y_primary_sf.has_value() ? reinterpret_cast<uint32_t*>(y_primary_sf->data_ptr<int32_t>()) : nullptr,
        .y_primary_sf_stride_token = y_primary_sf.has_value() and y_primary_sf->dim() == 2 ? y_primary_sf->stride(0) : 0,
        .y_primary_sf_stride_word = y_primary_sf.has_value() ? y_primary_sf->stride(1) : 0,
        .y_primary_sf_stride_mtile = y_primary_sf.has_value() and y_primary_sf->dim() == 4 ? y_primary_sf->stride(0) : 0,
        .y_shared_sf = y_shared_sf.has_value() ? reinterpret_cast<uint32_t*>(y_shared_sf->data_ptr<int32_t>()) : nullptr,
        .y_shared_sf_stride_word = y_shared_sf.has_value() ? y_shared_sf->stride(1) : 0,
    };

    const auto norm_partitions = get_sm90_norm_partitions(
        hidden, num_tokens, num_splits, num_sms, y_fp8.has_value(), norm_args.y_primary_sf_stride_mtile != 0);

    deep_jit::cuda::CompilerOptions compiler_options;
    // Compile
    const auto kernel = jit->compile("sm90_mega_mhc", std::format(R"(
#include <deep_gemm/impls/sm90_mega_mhc_inference.cuh>

using namespace deep_gemm::mega_mhc_inference;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_mega_mhc_impl<
        {}, {}, {},
        {}, {}, {}, {}, {}
    >);
}};
)",
        hidden, num_splits, num_sms,
        store_bf16,
        norm_args.y_fp8 != nullptr,
        shared_sf_block_m,
        norm_args.y_primary_sf_stride_mtile != 0,
        norm_partitions), compiler_options);

    // Launch
    jit->launch(
        kernel, {
            .num_smem_bytes = smem_size,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(mhc_layout::kNumThreads, 1, 1),
            .cooperative = true,
        },
        tensor_map_residual,
        tensor_map_x,
        tensor_map_fn,
        tensor_map_post_mix,
        tensor_map_comb_res_mix,
        tensor_map_shifted_prev_mix,
        tensor_map_new_residual,
        tensor_map_y_bf16,
        mix_args,
        norm_args,
        scratch.data_ptr(),
        split_barriers.data_ptr());
}

} // namespace deep_gemm
