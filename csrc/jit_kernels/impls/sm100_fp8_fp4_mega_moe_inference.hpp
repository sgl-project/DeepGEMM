#pragma once

#include <format>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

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

// Undo TRT's L2 shuffle: GMEM row 32*i3 + 8*i1 + i2 -> SMEM row 32*i3 + 4*i2 + i1.
static CUtensorMap make_trtllm_fp4_l2_tma_desc(
    const torch::Tensor& weights, const int inner_bytes, const int rows) {
    DG_HOST_ASSERT(weights.is_contiguous() and rows % 128 == 0);
    DG_HOST_ASSERT(inner_bytes % 128 == 0);
    CUtensorMap result;
    const cuuint64_t dims[4] = {static_cast<cuuint64_t>(inner_bytes), 4, 8,
                                static_cast<cuuint64_t>(rows / 32)};
    const cuuint64_t strides[3] = {8ull * inner_bytes,
                                   static_cast<cuuint64_t>(inner_bytes), 32ull * inner_bytes};
    const cuuint32_t box[4] = {128, 4, 8, 4};
    const cuuint32_t element_strides[4] = {1, 1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, weights.data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

// Row-shuffled (TRT) FP8 x FP4 weights (SM107 K=64 MMA): one 128x128 tile and one 512-byte scale slab per load
static CUtensorMap make_row_shuffled_fp8_fp4_tma_desc(
    const torch::Tensor& tensor, const int& n, const int& k, const bool& is_weight, const bool& is_l1) {
    DG_HOST_ASSERT(n % 128 == 0 and k % 128 == 0 and tensor.is_contiguous());
    const uint64_t width = is_weight ? k / 2 : k / 32;
    const uint64_t rows = n;
    DG_HOST_ASSERT(tensor.nbytes() >= rows * width);
    const uint64_t slabs = rows * width / 512;
    std::array<cuuint64_t, 5> dims{}, strides{};
    std::array<cuuint32_t, 5> box{}, steps{1, 1, 1, 1, 1};
    if (is_weight and is_l1) {
        dims = {width * 2, rows};
        strides = {width};
        box = {128, 128};
    } else if (is_weight) {
        dims = {width * 2, 4, 8, rows / 32};
        strides = {8 * width, width, 32 * width};
        box = {128, 4, 8, 4};
    } else if (is_l1) {
        dims = {128, slabs};
        strides = {512};
        box = {128, 1};
    } else {
        dims = {4, 4, 8, slabs};
        strides = {128, 16, 512};
        box = {4, 4, 8, 1};
    }
    CUtensorMap result;
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, is_weight ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B : CU_TENSOR_MAP_DATA_TYPE_UINT32,
        is_l1 ? 2 : 4, tensor.data_ptr(), dims.data(), strides.data(), box.data(), steps.data(),
        CU_TENSOR_MAP_INTERLEAVE_NONE, is_weight ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

// TRT SFs: [row block][k chunk][128 words]. L2 also undoes the 32-row shuffle.
static CUtensorMap make_trtllm_fp4_sf_tma_desc(
    const torch::Tensor& sf, const bool& is_l1,
    const int& num_row_blocks, const int& num_k_chunks,
    const int& box_k_chunks, const int& box_row_blocks) {
    DG_HOST_ASSERT(num_row_blocks > 0 and num_k_chunks > 0);
    DG_HOST_ASSERT(box_k_chunks <= num_k_chunks and box_row_blocks <= num_row_blocks);
    CUtensorMap result;
    const auto row_block_stride = static_cast<cuuint64_t>(num_k_chunks) * 512ull;
    const cuuint32_t element_strides[5] = {1, 1, 1, 1, 1};
    if (is_l1) {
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
    } else {
        const cuuint64_t dims[5] = {4, 4, 8, static_cast<cuuint64_t>(num_k_chunks),
                                    static_cast<cuuint64_t>(num_row_blocks)};
        const cuuint64_t strides[4] = {128ull, 16ull, 512ull, row_block_stride};
        const cuuint32_t box[5] = {4, 4, 8, static_cast<cuuint32_t>(box_k_chunks),
                                   static_cast<cuuint32_t>(box_row_blocks)};
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
            &result, CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, sf.data_ptr(), dims,
            strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    }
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
    const bool& trtllm_numerics = false,
    const int& split4_combine_max_tokens = 0,
    const bool& packed_topk = false,
    const int& packed_topk_first_expert = 0
) {
    const bool use_shuffled_weights = weight_layout == MegaMoEWeightLayout::RowShuffled;
    const bool use_up_gate_block16 = weight_layout == MegaMoEWeightLayout::UpGateBlock16;
    const bool use_interleaved_weights = weight_layout == MegaMoEWeightLayout::GateUpInterleaved or use_up_gate_block16;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Heuristics
    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        mma_kind, global_num_tokens,
        l1_weights.scalar_type() == kPackedFP4,
        gran_k);

    // One-rank token masks wait for their own pulls before the epilogue, so no pool block may wrap the ring
    if (config.use_simt_pull and num_ranks == 1 and num_shared_experts == 0 and num_tokens <= sched::kOneRankMaskMaxTokens) {
        const auto num_routed_tokens = num_tokens * std::min(num_topk, num_experts_per_rank);
        DG_HOST_ASSERT(num_ring_tokens / config.block_m >=
                       sched::get_num_max_pool_blocks(num_routed_tokens, num_experts_per_rank, config.block_m) and
                       "The ring cannot hold every pool block of a one-rank token-mask call (buffer sized without the SIMT pull?)");
    }

    if (use_shuffled_weights or use_interleaved_weights) {
        DG_HOST_ASSERT(num_shared_experts == 0);
        DG_HOST_ASSERT(config.block_n % 128 == 0 and config.block_k % (config.gran_k * 4) == 0);
    }
    // Row-shuffled weights: NVFP4, or packed FP4 under FP8 activations through the SM107 K=64 MMA
    const bool use_shuffled_fp8_fp4 = use_shuffled_weights and mma_kind == MmaKind::MXFP8FP4;
    if (use_shuffled_fp8_fp4) {
        DG_HOST_ASSERT(uses_packed_fp4_weights(config.mainloop) and config.block_n == 128 and config.block_k == 128);
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
    } else if (use_shuffled_weights) {
        DG_HOST_ASSERT(mma_kind == MmaKind::NVFP4);
    }

    // Make tensormap
    const bool is_packed_fp4 = mma_kind == MmaKind::NVFP4 or mma_kind == MmaKind::MXFP4;
    const int kGranK = config.gran_k;
    const int elem_bits = get_element_bits(mma_kind);
    const auto to_inner = [=](const int& num_elems) { return num_elems * elem_bits / 8; };
    const auto weight_tensor = [=](const torch::Tensor& t) { return is_packed_fp4 ? t.view(torch::kUInt8) : t; };
    const auto weight_inner = [=](const int& num_elems) { return is_packed_fp4 ? num_elems / 2 : num_elems; };
    const int block_k_inner = to_inner(config.block_k);
    const int sf_smem_outer_dim = ceil_div(config.block_k, kGranK * 4);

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
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        config.num_sf_ring_tokens, hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim, static_cast<int>(l1_acts_sf.stride(-1)));
    // TRT L1 rows are addressed as one 2D `[E * N, K]` matrix; the rest use the localizable 4D layout
    const auto tensor_map_l1_weights = use_interleaved_weights ?
        make_interleaved_l1_tma_desc(l1_weights, weight_inner(hidden),
                                     num_experts_per_rank * intermediate_hidden * 2,
                                     config.load_block_n, is_packed_fp4, use_up_gate_block16) :
        use_shuffled_fp8_fp4 ?
        make_row_shuffled_fp8_fp4_tma_desc(l1_weights, num_experts_per_rank * intermediate_hidden * 2, hidden, true, true) :
        use_shuffled_weights ?
        make_tma_2d_desc(weight_tensor(l1_weights),
                         weight_inner(hidden), num_experts_per_rank * intermediate_hidden * 2,
                         block_k_inner, config.load_block_n,
                         static_cast<int>(l1_weights.stride(-2)),
                         config.swizzle_weights_mode, 0, false, not is_packed_fp4) :
        make_tma_weights_3d_desc(weight_tensor(l1_weights), block_k_inner, config.load_block_n, routed_weights_swizzle_mode, not use_k64);
    const auto tensor_map_l1_weights_sf = use_interleaved_weights ? make_interleaved_l1_sf_tma_desc(
        l1_weights_sf, num_experts_per_rank * intermediate_hidden * 2 / 128,
        hidden / (kGranK * 4), sf_smem_outer_dim, is_packed_fp4, use_up_gate_block16) :
        use_shuffled_fp8_fp4 ?
        make_row_shuffled_fp8_fp4_tma_desc(l1_weights_sf, num_experts_per_rank * intermediate_hidden * 2, hidden, false, true) :
        use_shuffled_weights ? make_trtllm_fp4_sf_tma_desc(
        l1_weights_sf, true, num_experts_per_rank * intermediate_hidden * 2 / 128,
        hidden / (config.gran_k * 4), sf_smem_outer_dim, config.block_n / 128) :
        make_tma_sf_desc(cute::UMMA::Major::MN, l1_weights_sf,
                                                           intermediate_hidden * 2, hidden,
                                                           config.block_n, config.gran_k,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1)));
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    // Post-SwiGLU output has half the N width (`BLOCK_N / 2` per input tile),
    // so the swizzle mode is also halved (128 -> 64).
    const int l1_out_block_n_bytes = to_inner(config.block_n / 2);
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
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        config.num_sf_ring_tokens, intermediate_hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim, static_cast<int>(l2_acts_sf.stride(-1)));
    const auto tensor_map_l2_weights = use_shuffled_fp8_fp4 ?
        make_row_shuffled_fp8_fp4_tma_desc(l2_weights, num_experts_per_rank * hidden, intermediate_hidden, true, false) :
        use_shuffled_weights ? make_trtllm_fp4_l2_tma_desc(
        l2_weights, weight_inner(intermediate_hidden), num_experts_per_rank * hidden) :
        make_tma_weights_3d_desc(weight_tensor(l2_weights), block_k_inner, config.load_block_n, routed_weights_swizzle_mode, not use_k64);
    const auto tensor_map_l2_weights_sf = use_interleaved_weights ? make_trtllm_fp4_sf_tma_desc(
        l2_weights_sf, true, num_experts_per_rank * hidden / 128,
        intermediate_hidden / (kGranK * 4), sf_smem_outer_dim, config.block_n / 128) :
        use_shuffled_fp8_fp4 ?
        make_row_shuffled_fp8_fp4_tma_desc(l2_weights_sf, num_experts_per_rank * hidden, intermediate_hidden, false, false) :
        use_shuffled_weights ? make_trtllm_fp4_sf_tma_desc(
        l2_weights_sf, false, num_experts_per_rank * hidden / 128,
        intermediate_hidden / (config.gran_k * 4), sf_smem_outer_dim, config.block_n / 128) :
        make_tma_sf_desc(cute::UMMA::Major::MN, l2_weights_sf,
                                                           hidden, intermediate_hidden,
                                                           config.block_n, config.gran_k,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1)));

    // 8-row activation boxes: with a 16-row MMA each CTA of the cluster owns 8 rows
    const auto tensor_map_l1_acts_m8 = make_tma_2d_desc(l1_acts,
                                                        to_inner(hidden), config.num_ring_tokens,
                                                        block_k_inner, 8,
                                                        static_cast<int>(l1_acts.stride(-2)),
                                                        config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_m8 = make_tma_2d_desc(l2_acts,
                                                        to_inner(intermediate_hidden), config.num_ring_tokens,
                                                        block_k_inner, 8,
                                                        static_cast<int>(l2_acts.stride(-2)),
                                                        config.swizzle_acts_mode);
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
        {}, {}, {}, {},
        {}, {},
        {}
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
    config.gran_k,
    broadcast_y ? "true" : "false",
    trtllm_numerics ? "true" : "false",
    split4_combine_max_tokens,
    packed_topk ? "true" : "false"));
    // Launch
    launch_with_shared_memory_mode(
        get_smem_mode_for_mega_moe(config.smem_size), kernel, {
            .num_smem_bytes = config.smem_size,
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
        tensor_map_l1_acts_m8,
        tensor_map_l2_acts_m8,
        sm_locality_domains.data_ptr<uint8_t>(),
        packed_topk_first_expert);
}

} // namespace deep_gemm
