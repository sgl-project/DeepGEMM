#pragma once

#include <format>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/mega_moe.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

// `GateUpInterleaved` L1 rows interleave gate/up per row (gate 2i, up 2i+1). The descriptor loads them in
// the `megamoe` SMEM order: packed FP4 per 32 rows [g0 g2 .. g14 u0 u2 .. u14 g1 g3 .. g15 u1 u3 .. u15]
// (SMEM row 16e + 8p + q <- GMEM row 4q + 2e + p), FP8 per 16 rows [g0 .. g7 u0 .. u7]
// (SMEM row 8p + i <- GMEM row 2i + p).
// `UpGateBlock16` L1 rows per 16 pairs are [u0 .. u15 g0 .. g15]. The descriptor loads up before gate
// (the epilogue swaps the slots): packed FP4 per 32 rows [u0 u2 .. u14 g0 g2 .. g14 u1 u3 .. u15 g1 g3 .. g15]
// (SMEM row 16e + 8h + q <- GMEM row 16h + 2q + e), FP8 per 16 rows [u0 .. u7 g0 .. g7]
// (SMEM row 16k + 8h + i <- GMEM row 16h + 8k + i).
static CUtensorMap make_interleaved_l1_tma_desc(
    const torch::Tensor& weights, const int inner_bytes, const int rows,
    const int load_block_n, const bool packed_fp4, const bool up_gate_block16) {
    DG_HOST_ASSERT(weights.is_contiguous() and inner_bytes % 128 == 0);
    DG_HOST_ASSERT(rows % 32 == 0 and load_block_n % 32 == 0);
    CUtensorMap result;
    const cuuint64_t row = static_cast<cuuint64_t>(inner_bytes);
    if (up_gate_block16) {
        const cuuint64_t dims[5] = {row, 8, 2, 2, static_cast<cuuint64_t>(rows / 32)};
        const cuuint64_t strides[4] = {(packed_fp4 ? 2 : 1) * row, 16 * row, (packed_fp4 ? 1 : 8) * row, 32 * row};
        const cuuint32_t box[5] = {128, 8, 2, 2, static_cast<cuuint32_t>(load_block_n / 32)};
        const cuuint32_t element_strides[5] = {1, 1, 1, 1, 1};
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
            &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, weights.data_ptr(), dims,
            strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    } else if (packed_fp4) {
        const cuuint64_t dims[5] = {row, 8, 2, 2, static_cast<cuuint64_t>(rows / 32)};
        const cuuint64_t strides[4] = {4 * row, row, 2 * row, 32 * row};
        const cuuint32_t box[5] = {128, 8, 2, 2, static_cast<cuuint32_t>(load_block_n / 32)};
        const cuuint32_t element_strides[5] = {1, 1, 1, 1, 1};
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
            &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, weights.data_ptr(), dims,
            strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    } else {
        const cuuint64_t dims[4] = {row, 8, 2, static_cast<cuuint64_t>(rows / 16)};
        const cuuint64_t strides[3] = {2 * row, row, 16 * row};
        const cuuint32_t box[4] = {128, 8, 2, static_cast<cuuint32_t>(load_block_n / 16)};
        const cuuint32_t element_strides[4] = {1, 1, 1, 1};
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
            &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, weights.data_ptr(), dims,
            strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    }
    return result;
}

// `GateUpInterleaved` L1 SFs: CUTLASS 128x4 atoms (`[row block][k chunk][128 words]`, word
// 4 * (row % 32) + (row / 32) % 4) with the rows permuted as `make_interleaved_l1_tma_desc`.
// The row block and k chunk dims are flattened, so one load covers one row block.
static CUtensorMap make_interleaved_l1_sf_tma_desc(
    const torch::Tensor& sf, const int& num_row_blocks, const int& num_k_chunks,
    const int& box_k_chunks, const bool packed_fp4, const bool up_gate_block16) {
    DG_HOST_ASSERT(sf.is_contiguous() and box_k_chunks <= num_k_chunks);
    CUtensorMap result;
    const cuuint64_t dims[5] = {4, 8, 2, 2,
                                static_cast<cuuint64_t>(num_row_blocks) * num_k_chunks};
    // packed FP4: (q, p, e) rows 4q + 2e + p; FP8: (i, p, h) rows 16h + 2i + p (16-byte rows)
    // `UpGateBlock16` packed FP4: (q, h, e) rows 16h + 2q + e; FP8: (i, h, k) rows 16h + 8k + i
    const cuuint64_t strides[4] = {
        up_gate_block16 ? (packed_fp4 ? 32ull : 16ull) : (packed_fp4 ? 64ull : 32ull),
        up_gate_block16 ? 256ull : 16ull,
        up_gate_block16 ? (packed_fp4 ? 16ull : 128ull) : (packed_fp4 ? 32ull : 256ull),
        512ull};
    const cuuint32_t box[5] = {4, 8, 2, 2, static_cast<cuuint32_t>(box_k_chunks)};
    const cuuint32_t element_strides[5] = {1, 1, 1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, sf.data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

// TRT SFs: [row block][k chunk][128 words].
static CUtensorMap make_trtllm_fp4_sf_tma_desc(
    const torch::Tensor& sf,
    const int& num_row_blocks, const int& num_k_chunks,
    const int& box_k_chunks, const int& box_row_blocks) {
    DG_HOST_ASSERT(num_row_blocks > 0 and num_k_chunks > 0);
    DG_HOST_ASSERT(box_k_chunks <= num_k_chunks and box_row_blocks <= num_row_blocks);
    CUtensorMap result;
    const auto row_block_stride = static_cast<cuuint64_t>(num_k_chunks) * 512ull;
    const cuuint32_t element_strides[3] = {1, 1, 1};
    const cuuint64_t dims[3] = {128, static_cast<cuuint64_t>(num_k_chunks),
                                static_cast<cuuint64_t>(num_row_blocks)};
    const cuuint64_t strides[2] = {512ull, row_block_stride};
    const cuuint32_t box[3] = {128, static_cast<cuuint32_t>(box_k_chunks),
                               static_cast<cuuint32_t>(box_row_blocks)};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, sf.data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

static void sm100_fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& shared_l1_acts, const torch::Tensor& shared_l1_acts_sf,
    const torch::Tensor& shared_l2_acts, const torch::Tensor& shared_l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& shared_l1_weights_sf, const torch::Tensor& shared_l2_weights_sf,
    const torch::Tensor& sm_locality_domains,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const MegaMoEActivation& activation,
    const bool& fast_math,
    const bool& use_x_scales,
    const float* l1_alphas,
    const float* l2_alphas,
    const float* l2_act_scales,
    const float* post_expert_norm_weight,
    const bool& with_post_expert_norm,
    const bool& post_norm_weight_first,
    const float& post_norm_eps,
    const MmaKind& mma_kind,
    const bool& use_fp8_combine,
    const int& gran_k,
    const MegaMoEWeightLayout& weight_layout = MegaMoEWeightLayout::GateUpBlock8,
    const std::optional<int64_t>& global_num_tokens = std::nullopt,
    const float& situ_beta = 4.0f,
    const float& situ_linear_beta = 25.0f,
    const bool& broadcast_y = false,
    const bool& post_norm_per_expert_weight = false,
    const layout::MegaMoECombineEpilogueArgs& combine_epilogue = {}
) {
    const bool tiled = weight_layout == MegaMoEWeightLayout::RowShuffledTile256;
    const bool use_shuffled_weights = tiled or weight_layout == MegaMoEWeightLayout::RowShuffled;
    const bool use_up_gate_block16 = weight_layout == MegaMoEWeightLayout::UpGateBlock16;
    const bool use_interleaved_weights = weight_layout == MegaMoEWeightLayout::GateUpInterleaved or use_up_gate_block16;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const bool is_gated = is_gated_activation(activation);
    const int l1_shape_n = is_gated ? intermediate_hidden * 2 : intermediate_hidden;

    // Heuristics
    const MegaMoEConfigParams params{
        .num_ranks = num_ranks,
        .num_experts = num_experts,
        .num_experts_per_rank = num_experts_per_rank,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .num_tokens = num_tokens,
        .num_topk = num_topk,
        .hidden = hidden,
        .intermediate_hidden = intermediate_hidden,
        .num_ring_tokens = num_ring_tokens,
        .num_sf_ring_tokens = num_sf_ring_tokens,
        .mma_kind = mma_kind,
        .global_num_tokens = global_num_tokens,
        .fp4_weights = l1_weights.scalar_type() == kPackedFP4,
        .gran_k = gran_k,
        .has_shared = num_shared_experts > 0,
        .is_gated = is_gated,
        .use_fp8_combine = use_fp8_combine,
    };
    auto config = get_mega_moe_config(params);

    if (use_shuffled_weights or use_interleaved_weights) {
        DG_HOST_ASSERT(num_shared_experts == 0);
        DG_HOST_ASSERT(config.block_n % 128 == 0 and config.block_k % (config.gran_k * 4) == 0);
    }
    if (use_shuffled_weights) {
        DG_HOST_ASSERT(mma_kind == MmaKind::NVFP4);
        DG_HOST_ASSERT(l1_weights.is_contiguous() and l2_weights.is_contiguous());
    }

    const bool eligible = use_shuffled_weights and is_gated and
        y.scalar_type() == torch::kBFloat16 and not use_fp8_combine and not broadcast_y and not with_post_expert_norm and
        not combine_epilogue.rms_weights and not combine_epilogue.residual and not combine_epilogue.extra_residual and
        not combine_epilogue.residual_out and
        not config.use_l1_lead and num_experts_per_rank <= 64 and
        hidden == 7168 and intermediate_hidden == 5120 and config.block_k == 256 and
        config.num_ring_tokens >= layout::get_num_max_pool_tokens(num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    bool expert_tiles = false;
    if (eligible and deep_jit::get_env<int>("DG_MEGA_MOE_EXPERT_TILES", 0) == 1 and
        get_sm10x_arch() == SM10xArch::SM103 and mma_kind == MmaKind::NVFP4 and gran_k == 16 and
        deep_jit::get_env<std::string>("DG_MEGA_MOE_TILES").empty() and
        num_ring_tokens % kMegaMoEExpertPageM == 0 and num_ring_tokens / kMegaMoEExpertPageM < 65536) {
        const auto candidate = get_mega_moe_config(params, true);
        if (candidate.mainloop == MegaMoEMainloop::SM103UltraK96 and candidate.use_simt_pull and
            candidate.num_stages == kMegaMoEExpertStages and sched::paired_epilogue_stages(candidate.block_m) == 2 and
            candidate.num_epilogue_threads == 256 and
            candidate.store_block_m_l1 == 32 and candidate.store_block_m_l2 == 16 and
            num_ring_tokens / kMegaMoEExpertPageM * candidate.sf_block_m <= num_sf_ring_tokens and
            candidate.smem_size <= SM100ArchSpec::smem_capacity) {
            config = candidate;
            expert_tiles = true;
        }
    }
    if (tiled and not expert_tiles)
        DG_HOST_UNREACHABLE("trtllm_tile256 requires the SM103 expert-tile path: enable DG_MEGA_MOE_EXPERT_TILES and unset DG_MEGA_MOE_TILES");
    const auto pair_bytes = sched::paired_barrier_bytes(config.block_m);
    const bool pair_tasks = expert_tiles or (eligible and config.mainloop == MegaMoEMainloop::SM103UltraK96 and
        config.use_simt_pull and config.num_ring_tokens / config.block_m < 65536 and
        config.smem_size + pair_bytes <= SM100ArchSpec::smem_capacity and
        config.num_epilogue_threads == 256 and config.store_block_m_l1 == config.block_m / 4 and
        config.store_block_m_l2 == config.block_m / 4 and
        ((config.block_m == 64 and config.num_stages == 9) or (config.block_m == 128 and config.num_stages == 7)) and
        deep_jit::get_env<int>("DG_MEGA_MOE_PAIR_TASKS", 0) == 1);

    // Make tensormap
    const bool is_packed_fp4 = mma_kind == MmaKind::NVFP4 or mma_kind == MmaKind::MXFP4;
    const int kGranK = config.gran_k;
    const int elem_bits = get_element_bits(mma_kind);
    const auto to_inner = [=](const int& num_elems) { return num_elems * elem_bits / 8; };
    const auto weight_tensor = [=](const torch::Tensor& t) { return is_packed_fp4 ? t.view(torch::kUInt8) : t; };
    const auto weight_inner = [=](const int& num_elems) { return is_packed_fp4 ? num_elems / 2 : num_elems; };
    const int block_k_inner = to_inner(config.block_k);
    const int sf_smem_outer_dim = ceil_div(config.block_k, kGranK * 4);
    const auto make_act_sf_map = [&](const torch::Tensor& scales, int width) {
        if (expert_tiles) {
            constexpr int rows = sched::ExpertScaleLayout::kRows;
            const int pages = config.num_ring_tokens / kMegaMoEExpertPageM;
            const int columns = pages * (width / (kGranK * 4));
            DG_HOST_ASSERT(static_cast<int64_t>(rows) * columns <= scales.numel());
            return make_tma_2d_desc(scales, rows, columns, rows, sf_smem_outer_dim, rows, 0);
        }
        return make_tma_sf_desc(cute::UMMA::Major::MN, scales, config.num_sf_ring_tokens, width,
                                config.sf_block_m, kGranK, 1, 0, 0, false,
                                sf_smem_outer_dim, static_cast<int>(scales.stride(-1)));
    };

    // SM107 K=64 MMA: routed FP4 weights are loaded packed with 64B swizzle, and the shared expert's activations
    // and FP8 weights are loaded in 64-wide K halves with 64B swizzle
    const bool use_k64 = uses_packed_fp4_weights(config.mainloop);
    const int routed_weights_swizzle_mode = use_k64 ? 64 : config.swizzle_weights_mode;
    const int shared_block_k_inner = use_k64 ? block_k_inner / 2 : block_k_inner;
    const int shared_acts_swizzle_mode = use_k64 ? 64 : config.swizzle_acts_mode;
    const int shared_weights_swizzle_mode = use_k64 ? 64 : config.swizzle_weights_mode;
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     to_inner(hidden), config.num_ring_tokens,
                                                     block_k_inner, config.load_block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = make_act_sf_map(l1_acts_sf, hidden);
    const auto shuffled_weight_map = [&](const torch::Tensor& tensor, int inner, int outer) {
        const auto width = tiled ? block_k_inner : inner;
        const auto height = tiled ? outer * (inner / block_k_inner) : outer;
        return make_tma_2d_desc(weight_tensor(tensor), width, height, block_k_inner, config.load_block_n,
                                static_cast<int>(tensor.stride(-2)), config.swizzle_weights_mode, 0, false, not is_packed_fp4);
    };
    const auto tensor_map_l1_weights = use_interleaved_weights ?
        make_interleaved_l1_tma_desc(l1_weights, weight_inner(hidden),
                                     num_experts_per_rank * intermediate_hidden * 2,
                                     config.load_block_n, is_packed_fp4, use_up_gate_block16) :
        use_shuffled_weights ?
        shuffled_weight_map(l1_weights, weight_inner(hidden), num_experts_per_rank * intermediate_hidden * 2) :
        make_tma_weights_3d_desc(weight_tensor(l1_weights), block_k_inner, config.load_block_n, routed_weights_swizzle_mode, not use_k64);
    const auto tensor_map_l1_weights_sf = use_interleaved_weights ? make_interleaved_l1_sf_tma_desc(
        l1_weights_sf, num_experts_per_rank * intermediate_hidden * 2 / 128,
        hidden / (kGranK * 4), sf_smem_outer_dim, is_packed_fp4, use_up_gate_block16) :
        use_shuffled_weights ? make_trtllm_fp4_sf_tma_desc(
        l1_weights_sf, num_experts_per_rank * intermediate_hidden * 2 / 128,
        hidden / (config.gran_k * 4), sf_smem_outer_dim, config.block_n / 128) :
        make_tma_sf_desc(cute::UMMA::Major::MN, l1_weights_sf,
                                                           l1_shape_n, hidden,
                                                           config.block_n, config.gran_k,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1)));
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    // Gated activations halve the N width (`BLOCK_N / 2`, 64B swizzle); non-gated keep full `BLOCK_N` (128B swizzle).
    const int l1_out_block_n_bytes = to_inner(is_gated ? config.block_n / 2 : config.block_n);
    const auto tensor_map_l1_output = make_tma_2d_desc(l2_acts,
                                                       to_inner(intermediate_hidden), config.num_ring_tokens,
                                                       l1_out_block_n_bytes, config.store_block_m_l1,
                                                       static_cast<int>(l2_acts.stride(-2)),
                                                       l1_out_block_n_bytes);
    const auto tensor_map_l2_acts = make_tma_2d_desc(l2_acts,
                                                     to_inner(intermediate_hidden), config.num_ring_tokens,
                                                     block_k_inner, config.load_block_m,
                                                     static_cast<int>(l2_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    auto partial_act_maps = layout::MegaMoEPartialActMaps();
    constexpr auto kPartialRowStep = static_cast<int>(layout::MegaMoEPartialActMaps::kRowStep);
    for (int rows = kPartialRowStep; rows < config.load_block_m; rows += kPartialRowStep) {
        partial_act_maps.maps[0][rows / kPartialRowStep - 1] = make_tma_2d_desc(
            l1_acts, to_inner(hidden), config.num_ring_tokens, block_k_inner, rows,
            static_cast<int>(l1_acts.stride(-2)), config.swizzle_acts_mode);
        partial_act_maps.maps[1][rows / kPartialRowStep - 1] = make_tma_2d_desc(
            l2_acts, to_inner(intermediate_hidden), config.num_ring_tokens, block_k_inner, rows,
            static_cast<int>(l2_acts.stride(-2)), config.swizzle_acts_mode);
    }
    const auto tensor_map_l2_acts_sf = make_act_sf_map(l2_acts_sf, intermediate_hidden);
    const auto tensor_map_l2_weights = use_shuffled_weights ?
        shuffled_weight_map(l2_weights, weight_inner(intermediate_hidden), num_experts_per_rank * hidden) :
        make_tma_weights_3d_desc(weight_tensor(l2_weights), block_k_inner, config.load_block_n, routed_weights_swizzle_mode, not use_k64);
    const auto tensor_map_l2_weights_sf = use_interleaved_weights ? make_trtllm_fp4_sf_tma_desc(
        l2_weights_sf, num_experts_per_rank * hidden / 128,
        intermediate_hidden / (kGranK * 4), sf_smem_outer_dim, config.block_n / 128) :
        use_shuffled_weights ? make_trtllm_fp4_sf_tma_desc(
        l2_weights_sf, num_experts_per_rank * hidden / 128,
        intermediate_hidden / (config.gran_k * 4), sf_smem_outer_dim, config.block_n / 128) :
        make_tma_sf_desc(cute::UMMA::Major::MN, l2_weights_sf,
                                                           hidden, intermediate_hidden,
                                                           config.block_n, config.gran_k,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1)));

    const auto tensor_map_shared_l1_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_acts,
        to_inner(hidden), num_max_tokens_per_rank,
        shared_block_k_inner, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        shared_acts_swizzle_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_acts_sf,
        static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_acts_sf.stride(-1))) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc(weight_tensor(shared_l1_weights), shared_block_k_inner, config.load_block_n, shared_weights_swizzle_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_weights_sf,
        shared_intermediate_hidden * 2, hidden,
        config.block_n, config.gran_k,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_weights_sf.stride(-1))) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        to_inner(shared_intermediate_hidden), num_max_tokens_per_rank,
        l1_out_block_n_bytes, config.store_block_m_l1,
        static_cast<int>(shared_l2_acts.stride(-2)),
        l1_out_block_n_bytes) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        to_inner(shared_intermediate_hidden), num_max_tokens_per_rank,
        shared_block_k_inner, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        shared_acts_swizzle_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_acts_sf,
        static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_acts_sf.stride(-1))) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc(weight_tensor(shared_l2_weights), shared_block_k_inner, config.load_block_n, shared_weights_swizzle_mode) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_weights_sf,
        hidden, shared_intermediate_hidden,
        config.block_n, config.gran_k,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_weights_sf.stride(-1))) : tensor_map_l2_weights_sf;

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();

    const auto num_sms = get_num_sms_for_mega_moe();

    // Compile
    const auto kernel = jit->compile("sm100_fp8_fp4_mega_moe", std::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {}, {}, {},
        {}, {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {},
        {}, {},
        {},
        {},
        {}, {}, {}, {}, {},
        {}, {},
        {}, {}, {}, {}, {},
        {}, {}, {}, {}, {}, {}, {}, {}, {},
        {}, {}, {}, {}, {}, {}, {}
    >);
}};
)", num_max_tokens_per_rank,
    hidden, intermediate_hidden,
    num_experts, num_shared_experts,
    num_topk,
    config.block_m, config.block_n, config.block_k,
    config.store_block_m_l1, config.store_block_m_l2,
    config.sf_block_m, config.sf_block_n,
    to_mma_kind_name(mma_kind),
    config.num_ring_tokens,
    config.num_sf_ring_tokens,
    config.num_stages,
    config.num_bytes_per_pull,
    config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
    num_sms, num_ranks,
    to_string(activation_clamp), to_activation_name(activation),
    fast_math ? "true" : "false",
    use_x_scales ? "true" : "false",
    (l1_alphas != nullptr) ? "true" : "false",
    (l2_alphas != nullptr) ? "true" : "false",
    (l2_act_scales != nullptr) ? "true" : "false",
    use_fp8_combine ? "true" : "false",
    to_string(l1_weights.scalar_type()),
    to_string(situ_beta), to_string(situ_linear_beta),
    with_post_expert_norm ? "true" : "false",
    post_norm_weight_first ? "true" : "false",
    post_expert_norm_weight != nullptr ? "true" : "false",
    to_string(post_norm_eps),
    to_weight_layout_name(weight_layout),
    to_mainloop_name(config.mainloop),
    config.use_simt_pull ? "true" : "false",
    config.use_l1_lead ? "true" : "false",
    config.gran_k,
    broadcast_y ? "true" : "false",
    config.num_pull_tokens,
    combine_epilogue.rms_weights != nullptr ? "true" : "false",
    y.scalar_type() == torch::kFloat ? "true" : "false",
    post_norm_per_expert_weight ? "true" : "false",
    combine_epilogue.residual != nullptr ? "true" : "false",
    combine_epilogue.extra_residual != nullptr ? "true" : "false",
    combine_epilogue.residual_out != nullptr ? "true" : "false",
    y.scalar_type() == torch::kFloat8_e4m3fn ? "true" : "false",
    config.use_async_l2_release ? "true" : "false",
    pair_tasks ? "true" : "false",
    expert_tiles ? "true" : "false"));
    const int launch_smem = config.smem_size + (pair_tasks ? pair_bytes : 0);
    // Launch
    launch_with_shared_memory_mode(
        get_smem_mode_for_mega_moe(launch_smem), kernel, {
            .num_smem_bytes = launch_smem,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
        },
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        l1_alphas, l2_alphas, l2_act_scales,
        post_expert_norm_weight,
        num_tokens,
        layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        tensor_map_l1_acts,
        tensor_map_l1_acts_sf,
        tensor_map_l1_weights,
        tensor_map_l1_weights_sf,
        tensor_map_l1_output,
        tensor_map_l2_acts,
        tensor_map_l2_acts_sf,
        tensor_map_l2_weights,
        tensor_map_l2_weights_sf,
        tensor_map_shared_l1_acts,
        tensor_map_shared_l1_acts_sf,
        tensor_map_shared_l1_weights,
        tensor_map_shared_l1_weights_sf,
        tensor_map_shared_l1_output,
        tensor_map_shared_l2_acts,
        tensor_map_shared_l2_acts_sf,
        tensor_map_shared_l2_weights,
        tensor_map_shared_l2_weights_sf,
        sm_locality_domains.data_ptr<uint8_t>(),
        partial_act_maps,
        combine_epilogue);
}

} // namespace deep_gemm
