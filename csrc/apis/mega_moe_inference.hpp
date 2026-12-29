#pragma once

#include <functional>
#include <string>
#include <torch/torch.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

#include "../runtime/runtime.hpp"
#include "../jit_kernels/impls/sm100_bf16_mega_moe_inference.hpp"
#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp"
#include "../jit_kernels/impls/sm100_mega_moe_pre_dispatch.hpp"
#include "locality_domain.hpp"

namespace deep_gemm::mega {

static int get_token_alignment_for_mega_moe() {
    return layout::kLCMCandidateBlockM;
}

static int get_block_m_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const std::string& mma_type,
    const std::optional<int64_t>& global_num_tokens = std::nullopt) {
    DG_HOST_ASSERT(num_tokens >= 0);
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto [cluster_size, block_m, store_block_m_l1, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens,
                                      mma_kind, global_num_tokens);
    return block_m;
}

static std::tuple<int, int, int> get_granularities_for_mega_moe(
    std::optional<std::tuple<int, int, int>> recipe,
    const std::optional<std::tuple<int, int>>& recipe_a,
    const std::optional<std::tuple<int, int>>& recipe_b,
    const MmaKind& mma_kind) {
    if (not recipe_a.has_value() and not recipe.has_value())
        recipe = std::make_tuple(1, 1, get_sf_gran_k(mma_kind));

    DG_HOST_ASSERT(recipe_a.has_value() == recipe_b.has_value());
    DG_HOST_ASSERT(recipe_a.has_value() != recipe.has_value());

    if (recipe_a.has_value()) {
        const auto [gran_m, gran_k_a] = recipe_a.value();
        const auto [gran_n, gran_k_b] = recipe_b.value();
        DG_HOST_ASSERT(gran_k_a == gran_k_b and
                       "Mega-MoE requires one SF K granularity for the activations and the weights");
        return {gran_m, gran_n, gran_k_a};
    }
    const auto [gran_m, gran_n, gran_k] = recipe.value();
    return {gran_m, gran_n, gran_k};
}

static std::tuple<int64_t, std::function<std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor>(const torch::Tensor&)>>
get_symm_buffer_size_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const std::optional<std::tuple<int, int, int>>& recipe = std::nullopt,
    const std::optional<std::tuple<int, int>>& recipe_a = std::nullopt,
    const std::optional<std::tuple<int, int>>& recipe_b = std::nullopt,
    const std::optional<std::string>& shared_mma_type = std::nullopt) {
    DG_HOST_ASSERT(num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_shared_experts >= 0);

    // SiTU is implemented by the SM100 FP8xFP4/FP8xFP8/NVFP4 MegaMoE kernel;
    // ReLU2 is implemented by the SM100 FP8xFP4/FP8xFP8 MegaMoE kernel without shared experts.
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto shared_mma_kind = shared_mma_type.has_value() ? parse_mma_kind(shared_mma_type.value()) : mma_kind;
    const bool has_mixed_shared = num_shared_experts > 0 and shared_mma_kind != mma_kind;
    if (shared_mma_type.has_value() and shared_mma_kind != mma_kind) {
        DG_HOST_ASSERT(num_shared_experts > 0 and "`shared_mma_type` requires `num_shared_experts > 0`");
        DG_HOST_ASSERT(mma_kind != MmaKind::BF16 and "Mixed-precision shared experts require FP8/FP4 routed experts");
        DG_HOST_ASSERT(shared_mma_type.value() == "fp8xfp8" or shared_mma_type.value() == "bf16xbf16");
    }
    const auto activation_kind = parse_activation(activation);
    const bool is_gated = is_gated_activation(activation_kind);
    DG_HOST_ASSERT(activation_kind != MegaMoEActivation::SiTU or
                   mma_kind == MmaKind::MXFP8FP4 or mma_kind == MmaKind::NVFP4);
    const bool use_powlu = activation_kind == MegaMoEActivation::PowLU3p5;
    if (use_powlu) {
        DG_HOST_ASSERT(jit->device.get_arch_major() == 10 and mma_type == "fp8xfp4" and num_shared_experts == 0);
        DG_HOST_ASSERT(hidden > 0 and hidden % 256 == 0);
        DG_HOST_ASSERT(intermediate_hidden > 0 and intermediate_hidden % 128 == 0);
    }
    const bool use_relu2 = activation_kind == MegaMoEActivation::ReLU2;
    if (use_relu2) {
        DG_HOST_ASSERT(mma_kind == MmaKind::MXFP8FP4 and num_shared_experts == 0);
        DG_HOST_ASSERT(hidden > 0 and hidden % 256 == 0);
        DG_HOST_ASSERT(intermediate_hidden > 0 and intermediate_hidden % 256 == 0);
    }

    // Size for the full device so a launch under a lowered SM budget still fits;
    // a smaller grid's warmup terms round up by at most one full-grid wave.
    const auto num_sms = jit->device.get_num_sms();
    const int num_l1_n_clusters = (is_gated ? intermediate_hidden * 2 : intermediate_hidden) / 256;
    const int warmup_rounding_margin = ceil_div(num_sms / 2, num_l1_n_clusters);
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens = num_max_tokens_per_rank * num_ranks * num_active_topk;

    // Shared
    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Iterate all reachable block candidates to get the maximum ring size
    const bool reaches_256 = can_use_block_m_256(parse_mma_kind(mma_type));
    int num_ring_tokens = 0;
    for (const auto& block_m: layout::kCandidateBlockM) {
        if (block_m == 256 and not reaches_256)
            continue;
        const auto num_pool_blocks = ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
        const auto num_live_pool_blocks = sched::get_num_max_live_pool_blocks(
            num_pool_blocks, num_sms, hidden, intermediate_hidden, is_gated);
        num_ring_tokens = std::max(num_ring_tokens,
                                   std::min(num_pool_blocks, num_live_pool_blocks + warmup_rounding_margin) * block_m);
    }
    if (num_max_tokens_per_rank >= 6144) {
        // Preserve the tuned non-wrapping prefill path from dev. The dynamic
        // scheduler still uses a smaller live-ring bound for decode-sized
        // buffers, while large prefill allocations cover the full token pool.
        num_ring_tokens = layout::get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    }
    num_ring_tokens = math::align(num_ring_tokens, reaches_256 ? layout::kLCMCandidateBlockMWith256 : layout::kLCMCandidateBlockM);

    // Parse MMA type
    const auto with_sf = is_mma_with_sf(mma_kind);

    const bool host_use_fp8_combine = with_sf and deep_jit::get_env<int>("DG_USE_FP8_COMBINE") != 0;
    DG_HOST_ASSERT(not use_powlu or not host_use_fp8_combine);

    // Compute num_sf_ring_tokens (max across all candidate block sizes)
    int num_sf_ring_tokens = 0;
    if (with_sf) {
        for (auto block_m: layout::kCandidateBlockM) {
            if (block_m == 256 and not reaches_256)
                continue;
            num_sf_ring_tokens = std::max(
                num_sf_ring_tokens,
                layout::get_num_sf_ring_tokens(num_ring_tokens, block_m));
        }
    }

    // All buffers
    const auto [gran_m, gran_n, gran_k] =
        get_granularities_for_mega_moe(recipe, recipe_a, recipe_b, mma_kind);
    DG_HOST_ASSERT(gran_m == 1 and gran_n == 1);
    DG_HOST_ASSERT(gran_k == get_sf_gran_k(mma_kind) or gran_k == 128);
    DG_HOST_ASSERT((not use_powlu and not use_relu2) or gran_k == 32);
    DG_HOST_ASSERT(not has_mixed_shared or gran_k != 128);
    const MmaKind eff_shared_mma_kind = num_shared_experts > 0 ? shared_mma_kind : mma_kind;
    const auto mega_buffer = layout::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, num_sf_ring_tokens, mma_kind,
        num_shared_experts, host_use_fp8_combine, static_cast<uint32_t>(gran_k),
        eff_shared_mma_kind
    );

    // Activation layout: FP8 for MXFP8FP4, raw bytes holding 2 packed FP4 values for NVFP4/MXFP4
    const auto acts_dtype = with_sf ?
        (get_element_bits(mma_kind) == 4 ? torch::kUInt8 : torch::kFloat8_e4m3fn) : torch::kBFloat16;
    const int acts_storage_bits = static_cast<int>(c10::elementSize(acts_dtype)) * 8;
    const auto num_acts_cols = [=](const int& num_elems) {
        return num_elems * get_element_bits(mma_kind) / acts_storage_bits;
    };
    const auto num_sf_cols = [=](const int& num_elems) {
        return num_elems / (gran_k * 4);
    };

    const bool shared_with_sf = is_mma_with_sf(eff_shared_mma_kind);
    const auto shared_acts_dtype = shared_with_sf ?
        (get_element_bits(eff_shared_mma_kind) == 4 ? torch::kUInt8 : torch::kFloat8_e4m3fn) : torch::kBFloat16;
    const int shared_acts_storage_bits = static_cast<int>(c10::elementSize(shared_acts_dtype)) * 8;
    const int shared_gran_k = shared_with_sf ? (has_mixed_shared ? get_sf_gran_k(eff_shared_mma_kind) : gran_k) : 1;
    const auto num_shared_acts_cols = [=](const int& num_elems) {
        return num_elems * get_element_bits(eff_shared_mma_kind) / shared_acts_storage_bits;
    };
    const auto num_shared_sf_cols = [=](const int& num_elems) {
        return num_elems / (shared_gran_k * 4);
    };

    // Check SF buffer requirements
    if (with_sf) {
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(shared_intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(num_sf_ring_tokens % 4 == 0);
    }

    // Slice function: creates tensor views from the raw buffer.
    // NOTES: `x_sf` is K-major, while `l1_acts_sf` and `l2_acts_sf` are M-major
    auto slice_input_buffers = [=](const torch::Tensor& buffer) {
        auto x = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base)),
            {num_max_tokens_per_rank, num_acts_cols(hidden)},
            torch::TensorOptions().dtype(acts_dtype).device(buffer.device()));
        auto x_sf = with_sf ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base)),
            {num_max_tokens_per_rank, num_sf_cols(hidden)},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto topk_idx = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base)),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kInt64).device(buffer.device()));
        auto topk_weights = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base)),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));

        auto shared_l1_acts = has_mixed_shared ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l1_token_buffer.base)),
            {num_max_tokens_per_rank, num_shared_acts_cols(hidden)},
            torch::TensorOptions().dtype(shared_acts_dtype).device(buffer.device())) : x;
        auto shared_l1_acts_sf = (shared_with_sf and num_shared_experts > 0) ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l1_sf_buffer.base)),
            {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), num_shared_sf_cols(hidden)},
            {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts = num_shared_experts > 0 ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l2_token_buffer.base)),
            {num_max_tokens_per_rank, num_shared_acts_cols(shared_intermediate_hidden)},
            torch::TensorOptions().dtype(shared_acts_dtype).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts_sf = (shared_with_sf and num_shared_experts > 0) ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l2_sf_buffer.base)),
            {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), num_shared_sf_cols(shared_intermediate_hidden)},
            {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();

        auto l1_acts = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base)),
            {num_ring_tokens, num_acts_cols(hidden)},
            torch::TensorOptions().dtype(acts_dtype).device(buffer.device()));
        auto l1_acts_sf = with_sf ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base)),
            {num_sf_ring_tokens, num_sf_cols(hidden)},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto l2_acts = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base)),
            {num_ring_tokens, num_acts_cols(intermediate_hidden)},
            torch::TensorOptions().dtype(acts_dtype).device(buffer.device()));
        auto l2_acts_sf = with_sf ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l2_sf_buffer.base)),
            {num_sf_ring_tokens, num_sf_cols(intermediate_hidden)},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto x_scales = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_x_scales_buffer.base)),
            {num_max_tokens_per_rank},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, x_scales);
    };
    return {mega_buffer.get_num_bytes(), slice_input_buffers};
}

static void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::optional<std::tuple<int, int, int>>& recipe,
    const std::optional<std::tuple<int, int>>& recipe_a,
    const std::optional<std::tuple<int, int>>& recipe_b,
    const std::string& mma_type,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const bool& use_x_scales,
    const std::optional<torch::Tensor>& l1_alphas,
    const std::optional<torch::Tensor>& l2_alphas,
    const std::optional<torch::Tensor>& l2_act_scales,
    const bool& post_expert_norm = false,
    const std::optional<torch::Tensor>& post_expert_norm_weight = std::nullopt,
    const float& post_expert_norm_eps = 1e-6f,
    const bool& post_expert_norm_weight_first = false,
    const std::string& weight_layout_str = "gate_up_block8",
    const std::optional<int64_t>& global_num_tokens = std::nullopt,
    const bool& broadcast_y = false,
    const std::optional<torch::Tensor>& rms_weights = std::nullopt,
    const std::optional<float>& rms_eps = std::nullopt,
    const float& rms_weight_offset = 0.0f,
    const std::optional<torch::Tensor>& residual = std::nullopt,
    const std::optional<torch::Tensor>& extra_residual = std::nullopt,
    const std::optional<torch::Tensor>& residual_out = std::nullopt,
    const std::optional<torch::Tensor>& y_sf = std::nullopt,
    const std::optional<std::string>& shared_mma_type = std::nullopt
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    // `y` is BF16, FP32, or FP8 E4M3 (MXFP8 with `y_sf`); RMSNorm weights match `y` (BF16 for FP8 `y`)
    const bool is_y_mxfp8 = y.scalar_type() == torch::kFloat8_e4m3fn;
    DG_HOST_ASSERT((y.scalar_type() == torch::kBFloat16 or y.scalar_type() == torch::kFloat or is_y_mxfp8) and y.is_contiguous());
    DG_HOST_ASSERT(y.scalar_type() == torch::kBFloat16 or not broadcast_y);
    DG_HOST_ASSERT(is_y_mxfp8 == y_sf.has_value());
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(y.data_ptr()) % (y.scalar_type() == torch::kFloat ? 32 : (is_y_mxfp8 ? 8 : 16)) == 0);
    if (rms_weights.has_value()) {
        const auto expected_w_dtype = y.scalar_type() == torch::kFloat ? torch::kFloat : torch::kBFloat16;
        DG_HOST_ASSERT(rms_weights->dim() == 1 and rms_weights->size(0) == y.size(-1));
        DG_HOST_ASSERT(rms_weights->scalar_type() == expected_w_dtype and rms_weights->is_contiguous());
        DG_HOST_ASSERT(rms_weights->device() == y.device());
        DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(rms_weights->data_ptr()) % 16 == 0);
        DG_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }
    DG_HOST_ASSERT(not extra_residual.has_value() or residual.has_value());
    DG_HOST_ASSERT(not residual_out.has_value() or residual.has_value());
    if (residual.has_value()) {
        DG_HOST_ASSERT(not broadcast_y and y.scalar_type() != torch::kFloat);
        auto check_res_tensor = [&](const torch::Tensor& t) {
            DG_HOST_ASSERT(t.dim() == 2 and t.size(0) == y.size(0) and t.size(1) == y.size(1));
            DG_HOST_ASSERT(t.scalar_type() == torch::kBFloat16 and t.is_contiguous());
            DG_HOST_ASSERT(t.device() == y.device());
            DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0);
        };
        check_res_tensor(residual.value());
        if (extra_residual.has_value())
            check_res_tensor(extra_residual.value());
        if (residual_out.has_value())
            check_res_tensor(residual_out.value());
    }
    int64_t y_sf_stride_i32 = 0;
    bool y_sf_swizzled = false;
    if (y_sf.has_value()) {
        const int64_t m = y.size(0), d = y.size(1);
        DG_HOST_ASSERT(d > 0 and d % 128 == 0);
        const auto& s = y_sf.value();
        DG_HOST_ASSERT(s.scalar_type() == torch::kInt32 and s.device() == y.device());
        if (s.dim() == 4) {
            const int64_t row_tiles = (m + 127) / 128;
            const int64_t num_g4 = d / 128;
            DG_HOST_ASSERT(s.size(0) == row_tiles and s.size(1) == num_g4 and
                           s.size(2) == 32 and s.size(3) == 4 and s.is_contiguous());
            y_sf_stride_i32 = num_g4;
            y_sf_swizzled = true;
        } else {
            DG_HOST_ASSERT(s.dim() == 2 and s.size(0) == m and s.size(1) == d / 128 and
                           (m <= 1 or s.stride(0) == 1) and s.stride(1) >= m);
            y_sf_stride_i32 = s.stride(1);
        }
        DG_HOST_ASSERT(y_sf_stride_i32 >= 0 and y_sf_stride_i32 <= std::numeric_limits<uint32_t>::max());
    }
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;
    const auto weight_layout = parse_weight_layout(weight_layout_str);
    const bool use_shuffled_weights = weight_layout == MegaMoEWeightLayout::RowShuffled;
    const bool use_interleaved_weights = weight_layout == MegaMoEWeightLayout::GateUpInterleaved or
                                         weight_layout == MegaMoEWeightLayout::UpGateBlock16;

    // Config checks; a broadcast `y` holds every rank's rows (rank-major) inside the symmetric buffer
    const auto num_ranks_y = broadcast_y ? static_cast<int>(sym_buffer_ptrs.size()) : 1;
    DG_HOST_ASSERT(y.size(0) % num_ranks_y == 0);
    // NOTES: an empty `y` has a null `data_ptr()`, so locate it through its storage
    const int64_t y_offset = broadcast_y ?
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(y.storage().data()) - reinterpret_cast<uintptr_t>(sym_buffer.data_ptr())) +
        y.storage_offset() * y.element_size() : 0;
    DG_HOST_ASSERT(not broadcast_y or (y_offset >= 0 and y_offset + static_cast<int64_t>(y.nbytes()) <= static_cast<int64_t>(sym_buffer.nbytes())));
    const auto num_tokens = static_cast<int>(y.size(0)) / num_ranks_y;
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto [gran_m, gran_n, gran_k] =
        get_granularities_for_mega_moe(recipe, recipe_a, recipe_b, mma_kind);
    const bool blockwise_128 = gran_k == 128;
    DG_HOST_ASSERT(gran_m == 1 and gran_n == 1);
    DG_HOST_ASSERT(gran_k == 32 or gran_k == 16 or gran_k == 128);
    if (mma_kind != MmaKind::MXFP8FP4 and mma_kind != MmaKind::MXFP4 and mma_kind != MmaKind::NVFP4)
        DG_HOST_UNREACHABLE("`" + mma_type + "` activations are not implemented by the SM100 "
                            "mega-MoE kernel (only `fp8xfp4`, `mxf4xmxf4` and `nvfp4xnvfp4` are); "
                            "allocate the symmetric buffer with one of those");
    // Blockwise-128 SFs only exist for FP8 e4m3 operands under `fp8xfp4`
    DG_HOST_ASSERT(not blockwise_128 or mma_kind == MmaKind::MXFP8FP4);
    if (gran_k != get_sf_gran_k(mma_kind) and not blockwise_128)
        DG_HOST_UNREACHABLE("recipe K granularity " + std::to_string(gran_k) +
                            " does not match `" + mma_type + "` (expected " +
                            std::to_string(get_sf_gran_k(mma_kind)) + ", or 128 for blockwise-128 FP8 SFs)");
    DG_HOST_ASSERT(not use_x_scales or mma_kind == MmaKind::NVFP4);
    DG_HOST_ASSERT(not use_shuffled_weights or mma_kind == MmaKind::NVFP4);
    const auto activation_kind = parse_activation(activation);
    const bool is_gated = is_gated_activation(activation_kind);
    const bool is_relu2 = activation_kind == MegaMoEActivation::ReLU2;
    DG_HOST_ASSERT(activation_kind != MegaMoEActivation::SiTU or
                   mma_kind == MmaKind::MXFP8FP4 or mma_kind == MmaKind::NVFP4);
    DG_HOST_ASSERT(activation_kind != MegaMoEActivation::SiTU or not activation_clamp_opt.has_value());
    if (activation_kind == MegaMoEActivation::PowLU3p5) {
        DG_HOST_ASSERT(mma_type == "fp8xfp4" and gran_k == 32 and
                       weight_layout == MegaMoEWeightLayout::GateUpBlock8);
        DG_HOST_ASSERT(not shared_l1_weights_tuple_opt.has_value() and not post_expert_norm);
        DG_HOST_ASSERT(not broadcast_y and not fast_math);
    }
    if (is_relu2) {
        DG_HOST_ASSERT(mma_kind == MmaKind::MXFP8FP4 and gran_k == 32);
        DG_HOST_ASSERT(weight_layout == MegaMoEWeightLayout::GateUpBlock8);
        DG_HOST_ASSERT(not activation_clamp_opt.has_value() and not shared_l1_weights_tuple_opt.has_value());
    }
    // K3 SiTU config (activation_situ_{beta,linear_beta}). Passed to the kernel as template
    // parameters: it only takes its equal-transform shortcut for this pair, and computes the
    // literal SiTU for any other.
    const float situ_beta = 4.0f;
    const float situ_linear_beta = 25.0f;
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);

    // Tensor checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_experts_per_rank, l1_n, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    DG_HOST_ASSERT(not use_shuffled_weights or not is_localized(l1_weights));
    DG_HOST_ASSERT(not use_interleaved_weights or not is_localized(l1_weights));
    const auto weight_dtype = l1_weights.scalar_type();
    DG_HOST_ASSERT(weight_dtype == torch::kFloat8_e4m3fn or weight_dtype == kPackedFP4);
    DG_HOST_ASSERT(activation_kind != MegaMoEActivation::PowLU3p5 or weight_dtype == kPackedFP4);
    DG_HOST_ASSERT(not use_interleaved_weights or mma_kind == MmaKind::NVFP4 or
                   (mma_kind == MmaKind::MXFP8FP4 and weight_dtype == torch::kFloat8_e4m3fn));
    DG_HOST_ASSERT(l2_weights.scalar_type() == weight_dtype);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(y.dim() == 2 and y.size(1) == hidden);
    const int l1_n_expected = is_gated ? 2 * intermediate_hidden : intermediate_hidden;
    DG_HOST_ASSERT(l1_n == l1_n_expected);

    // Check weight SF layout for byte-packing, MN-major, and TMA alignment
    constexpr int kGranMN = 1;
    const int kGranK = gran_k;
    // TRT weights require matching dense TRT scales; descriptors encode their layout.
    if (use_shuffled_weights or use_interleaved_weights)
        DG_HOST_ASSERT(l1_weights_sf.is_contiguous() and l2_weights_sf.is_contiguous());
    if (use_interleaved_weights) {
        // CUTLASS 128x4 atoms: one byte per (row, K group) over 128-row-padded rows
        DG_HOST_ASSERT(l1_n_expected % 128 == 0 and hidden % 128 == 0);
        DG_HOST_ASSERT(l1_weights_sf.nbytes() == int64_t(num_experts_per_rank) * l1_n_expected * (hidden / kGranK));
        DG_HOST_ASSERT(l2_weights_sf.nbytes() == int64_t(num_experts_per_rank) * hidden * (intermediate_hidden / kGranK));
    } else {
        check_sf_layout(l1_weights_sf, l1_n_expected, hidden, kGranMN, kGranK,
                        num_experts_per_rank, not use_shuffled_weights, false, torch::kInt);
        check_sf_layout(l2_weights_sf, hidden, intermediate_hidden, kGranMN, kGranK,
                        num_experts_per_rank, not use_shuffled_weights, false, torch::kInt);
    }

    const MmaKind shared_mma_kind = shared_mma_type.has_value() ? parse_mma_kind(shared_mma_type.value()) : mma_kind;
    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::Tensor shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf;
    if (shared_l1_weights_tuple_opt.has_value()) {
        std::tie(shared_l1_weights, shared_l1_weights_sf) = shared_l1_weights_tuple_opt.value();
        std::tie(shared_l2_weights, shared_l2_weights_sf) = shared_l2_weights_tuple_opt.value();
        const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
        const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
        DG_HOST_ASSERT(is_localized(shared_l1_weights) == is_localized(l1_weights));
        DG_HOST_ASSERT(is_localized(shared_l2_weights) == is_localized(l2_weights));
        shared_intermediate_hidden = shared_l2_k;
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_k == hidden);
        DG_HOST_ASSERT(shared_l2_n == hidden);
        if (shared_mma_kind != mma_kind) {
            DG_HOST_ASSERT(shared_mma_type.has_value() and
                           (shared_mma_type.value() == "fp8xfp8" or shared_mma_type.value() == "bf16xbf16"));
            DG_HOST_ASSERT(not blockwise_128);
        }
        if (shared_mma_kind == MmaKind::BF16) {
            DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kBFloat16);
            DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::kBFloat16);
            DG_HOST_ASSERT(not shared_l1_weights_sf.defined() and not shared_l2_weights_sf.defined());
        } else {
            const bool shared_is_packed_fp4 = shared_mma_kind == MmaKind::MXFP4 or shared_mma_kind == MmaKind::NVFP4;
            const auto shared_weight_dtype = shared_is_packed_fp4 ? kPackedFP4 : torch::kFloat8_e4m3fn;
            const int shared_gran_k = (shared_mma_kind != mma_kind) ? get_sf_gran_k(shared_mma_kind) : kGranK;
            DG_HOST_ASSERT(shared_l1_weights.scalar_type() == shared_weight_dtype);
            DG_HOST_ASSERT(shared_l2_weights.scalar_type() == shared_weight_dtype);
            DG_HOST_ASSERT(shared_l1_weights_sf.defined() and shared_l2_weights_sf.defined());
            check_sf_layout(shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden, kGranMN, shared_gran_k,
                            std::nullopt, true, false, torch::kInt);
            check_sf_layout(shared_l2_weights_sf, hidden, shared_intermediate_hidden, kGranMN, shared_gran_k,
                            std::nullopt, true, false, torch::kInt);
        }
    } else {
        DG_HOST_ASSERT(not shared_mma_type.has_value() or shared_mma_kind == mma_kind);
    }

    // Check stats counter
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto [num_required_bytes, slice] = get_symm_buffer_size_for_mega_moe(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        mma_type, activation, num_shared_experts, recipe, recipe_a, recipe_b,
        num_shared_experts > 0 ? shared_mma_type : std::nullopt
    );
    if (sym_buffer.nbytes() < static_cast<size_t>(num_required_bytes))
        DG_HOST_UNREACHABLE("symmetric buffer is " + std::to_string(sym_buffer.nbytes()) +
                            " bytes but `" + mma_type + "`/`" + activation + "` with " +
                            std::to_string(num_shared_experts) + " shared expert(s) needs " +
                            std::to_string(num_required_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    if (l1_alphas.has_value()) {
        DG_HOST_ASSERT(mma_kind == MmaKind::NVFP4);
        DG_HOST_ASSERT(l1_alphas->scalar_type() == torch::kFloat);
        DG_HOST_ASSERT(l1_alphas->is_contiguous());
        DG_HOST_ASSERT(l1_alphas->dim() == 2);
        DG_HOST_ASSERT(l1_alphas->size(0) == num_experts_per_rank);
        DG_HOST_ASSERT(l1_alphas->size(1) == 2);
    }

    if (l2_alphas.has_value()) {
        DG_HOST_ASSERT(mma_kind == MmaKind::NVFP4);
        DG_HOST_ASSERT(l2_alphas->scalar_type() == torch::kFloat);
        DG_HOST_ASSERT(l2_alphas->is_contiguous());
        DG_HOST_ASSERT(l2_alphas->dim() == 1);
        DG_HOST_ASSERT(l2_alphas->size(0) == num_experts_per_rank);
    }

    // Per-expert fc2 input global scales, `[num_experts_per_rank]` FP32
    if (l2_act_scales.has_value()) {
        DG_HOST_ASSERT(mma_kind == MmaKind::NVFP4);
        DG_HOST_ASSERT(l2_act_scales->scalar_type() == torch::kFloat);
        DG_HOST_ASSERT(l2_act_scales->is_contiguous());
        DG_HOST_ASSERT(l2_act_scales->dim() == 1);
        DG_HOST_ASSERT(l2_act_scales->size(0) == num_experts_per_rank);
    }

    DG_HOST_ASSERT(post_expert_norm or not post_expert_norm_weight.has_value());
    DG_HOST_ASSERT(not post_expert_norm or num_shared_experts == 0);
    DG_HOST_ASSERT(not post_expert_norm or post_expert_norm_eps >= 0.0f);
    bool post_norm_per_expert_weight = false;
    if (post_expert_norm_weight.has_value()) {
        const auto& w = post_expert_norm_weight.value();
        DG_HOST_ASSERT(w.device() == y.device() and w.scalar_type() == torch::kFloat);
        DG_HOST_ASSERT(w.is_contiguous() and (w.dim() == 1 or w.dim() == 2));
        if (w.dim() == 1) {
            DG_HOST_ASSERT(w.size(0) == hidden);
        } else {
            DG_HOST_ASSERT(w.size(0) == num_experts_per_rank and w.size(1) == hidden);
            DG_HOST_ASSERT(not post_expert_norm_weight_first);
            post_norm_per_expert_weight = true;
        }
    }

    // Already registered tensors
    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, x_scales] = slice(sym_buffer);
    const bool use_fp8_combine = deep_jit::get_env<int>("DG_USE_FP8_COMBINE") != 0;
    DG_HOST_ASSERT(not use_fp8_combine or (not residual.has_value() and not is_y_mxfp8));

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_fp8_fp4_mega_moe(y,
                               l1_acts, l1_acts_sf,
                               l2_acts, l2_acts_sf,
                               shared_l1_acts, shared_l1_acts_sf,
                               shared_l2_acts, shared_l2_acts_sf,
                               l1_weights, l2_weights,
                               l1_weights_sf, l2_weights_sf,
                               shared_l1_weights, shared_l2_weights,
                               shared_l1_weights_sf, shared_l2_weights_sf,
                               locality_domain::get_balanced_sm_locality_domains(),
                               cumulative_local_expert_recv_stats,
                               sym_buffer_ptrs,
                               rank_idx, num_max_tokens_per_rank,
                               num_experts_per_rank,
                               num_shared_experts,
                               num_tokens, num_topk,
                               hidden, intermediate_hidden,
                               activation_clamp, activation_kind, fast_math,
                               use_x_scales,
                               l1_alphas.has_value()
                                   ? l1_alphas->const_data_ptr<float>() : nullptr,
                               l2_alphas.has_value()
                                   ? l2_alphas->const_data_ptr<float>() : nullptr,
                               l2_act_scales.has_value()
                                   ? l2_act_scales->const_data_ptr<float>() : nullptr,
                               post_expert_norm_weight.has_value()
                                   ? post_expert_norm_weight->const_data_ptr<float>() : nullptr,
                               post_expert_norm,
                               post_expert_norm_weight_first,
                               post_expert_norm_eps,
                               mma_kind,
                               use_fp8_combine, gran_k, weight_layout, global_num_tokens,
                               situ_beta, situ_linear_beta, broadcast_y,
                               post_norm_per_expert_weight,
                               layout::MegaMoECombineEpilogueArgs{
                                   .rms_weights = rms_weights.has_value() ? rms_weights->data_ptr() : nullptr,
                                   .rms_eps = rms_eps.value_or(0.0f),
                                   .rms_weight_offset = rms_weight_offset,
                                   .residual = residual.has_value() ? residual->data_ptr() : nullptr,
                                   .extra_residual = extra_residual.has_value() ? extra_residual->data_ptr() : nullptr,
                                   .residual_out = residual_out.has_value() ? residual_out->data_ptr() : nullptr,
                                   .y_sf = y_sf.has_value() ? y_sf->data_ptr<int32_t>() : nullptr,
                                   .y_sf_stride_i32 = static_cast<uint32_t>(y_sf_stride_i32),
                                   .y_sf_swizzled = y_sf_swizzled,
                               },
                               num_shared_experts > 0 ? std::make_optional(shared_mma_kind) : std::nullopt);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the symmetric buffer for debug mode, except a broadcast `y`
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG")) {
        if (broadcast_y) {
            sym_buffer.slice(0, 0, y_offset).zero_();
            sym_buffer.slice(0, y_offset + static_cast<int64_t>(y.nbytes())).zero_();
        } else {
            sym_buffer.zero_();
        }
    }
}

static void bf16_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const std::optional<torch::Tensor>& shared_l1_weights_opt,
    const std::optional<torch::Tensor>& shared_l2_weights_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const bool& post_expert_norm = false,
    const std::optional<torch::Tensor>& post_expert_norm_weight = std::nullopt,
    const float& post_expert_norm_eps = 1e-6f,
    const bool& post_expert_norm_weight_first = false,
    const std::string& weight_layout_str = "gate_up_block8",
    const std::optional<int64_t>& global_num_tokens = std::nullopt
) {
    // Config checks
    const auto num_tokens = static_cast<int>(y.size(0));
    const auto weight_layout = parse_weight_layout(weight_layout_str);
    DG_HOST_ASSERT(weight_layout != MegaMoEWeightLayout::GateUpInterleaved and
                   weight_layout != MegaMoEWeightLayout::UpGateBlock16);
    const bool use_shuffled_weights = weight_layout == MegaMoEWeightLayout::RowShuffled;
    DG_HOST_ASSERT(parse_activation(activation) == MegaMoEActivation::SwiGLU);
    DG_HOST_ASSERT(shared_l1_weights_opt.has_value() == shared_l2_weights_opt.has_value());

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);

    // Tensor checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    DG_HOST_ASSERT(not use_shuffled_weights or not is_localized(l1_weights));
    DG_HOST_ASSERT(l1_weights.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(l2_weights.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(y.dim() == 2 and y.size(1) == hidden);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::Tensor shared_l1_weights, shared_l2_weights;
    if (shared_l1_weights_opt.has_value()) {
        shared_l1_weights = shared_l1_weights_opt.value();
        shared_l2_weights = shared_l2_weights_opt.value();
        const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
        const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
        DG_HOST_ASSERT(is_localized(shared_l1_weights) == is_localized(l1_weights));
        DG_HOST_ASSERT(is_localized(shared_l2_weights) == is_localized(l2_weights));
        shared_intermediate_hidden = shared_l2_k;
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_k == hidden);
        DG_HOST_ASSERT(shared_l2_n == hidden);
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kBFloat16);
        DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::kBFloat16);
    }

    // Check stats counter
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto [num_required_bytes, slice] = get_symm_buffer_size_for_mega_moe(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        "bf16xbf16", activation, num_shared_experts
    );
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    DG_HOST_ASSERT(post_expert_norm or not post_expert_norm_weight.has_value());
    DG_HOST_ASSERT(not post_expert_norm or num_shared_experts == 0);
    DG_HOST_ASSERT(not post_expert_norm or post_expert_norm_eps >= 0.0f);
    if (post_expert_norm_weight.has_value()) {
        DG_HOST_ASSERT(post_expert_norm_weight->scalar_type() == torch::kFloat);
        DG_HOST_ASSERT(post_expert_norm_weight->is_contiguous());
        DG_HOST_ASSERT(post_expert_norm_weight->dim() == 1);
        DG_HOST_ASSERT(post_expert_norm_weight->size(0) == hidden);
        DG_HOST_ASSERT(post_expert_norm_weight->device() == y.device());
    }

    // Already registered tensors
    const auto [x, _x_sf, topk_idx, topk_weights,
                shared_l1_acts, _shared_l1_acts_sf, shared_l2_acts, _shared_l2_acts_sf,
                l1_acts, _l1_acts_sf, l2_acts, _l2_acts_sf, _x_scales] = slice(sym_buffer);

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_bf16_mega_moe(y,
                            l1_acts, l2_acts,
                            shared_l1_acts, shared_l2_acts,
                            l1_weights, l2_weights,
                            shared_l1_weights, shared_l2_weights,
                            locality_domain::get_balanced_sm_locality_domains(),
                            cumulative_local_expert_recv_stats,
                            sym_buffer_ptrs,
                            rank_idx, num_max_tokens_per_rank,
                            num_experts_per_rank,
                            num_shared_experts,
                            num_tokens, num_topk,
                            hidden, intermediate_hidden,
                            activation_clamp, fast_math,
                            post_expert_norm_weight.has_value()
                                ? post_expert_norm_weight->const_data_ptr<float>() : nullptr,
                            post_expert_norm, post_expert_norm_weight_first,
                            post_expert_norm_eps, weight_layout, global_num_tokens);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        sym_buffer.zero_();
}

#ifndef DG_USE_TORCH_LIBRARY
static void register_apis(pybind11::module_& m) {
    m.def("get_token_alignment_for_mega_moe", &get_token_alignment_for_mega_moe);
    m.def("get_block_m_for_mega_moe", &get_block_m_for_mega_moe);
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe);
    m.def("bf16_mega_moe", &bf16_mega_moe);
    m.def("mega_moe_pre_dispatch", &mega_moe_pre_dispatch,
          pybind11::arg("x"),
          pybind11::arg("topk_idx"),
          pybind11::arg("topk_weights"),
          pybind11::arg("buf_x"),
          pybind11::arg("buf_x_sf"),
          pybind11::arg("buf_topk_idx"),
          pybind11::arg("buf_topk_weights"),
          pybind11::arg("num_tokens"),
          pybind11::arg("group_size") = 32,
          pybind11::arg("mma_type") = "fp8xfp4",
          pybind11::arg("buf_x_scales") = std::nullopt,
          pybind11::arg("expert_scales") = std::nullopt,
          pybind11::arg("buf_shared_x") = std::nullopt,
          pybind11::arg("buf_shared_x_sf") = std::nullopt,
          pybind11::arg("shared_block_m") = 0);
}

#endif

} // namespace deep_gemm::mega
