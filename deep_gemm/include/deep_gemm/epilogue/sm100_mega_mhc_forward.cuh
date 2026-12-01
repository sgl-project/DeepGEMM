#pragma once

#include <type_traits>

#include <cute/arch/cluster_sm90.hpp>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/ptx/math.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/layout/mega_mhc.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/scheduler/mega_mhc_inference.cuh>

namespace deep_gemm::epilogue::mega_mhc {

using namespace layout::mega_mhc;

// Shared affine/Sinkhorn phase after either warp or warpgroup Split-K reduction.
template <uint32_t kHidden, bool kSaveStats = false>
CUTLASS_DEVICE void finish_mix(float hc_output, const float hc_norm_sqr_sum,
                               const MixArgs& mix_args, const MixSaveArgs& save_args,
                               const uint32_t& token_idx, const uint32_t& lane_idx) {
    const bool is_hc_output_lane = lane_idx < kNumHCOutputs;
    hc_output = is_hc_output_lane ? hc_output : 0.0f;
    // NOTES: the backward rebuilds the mix value as `hc_output * hc_rms_scale`, so this
    // expression must stay identical to the one in the backward's `prepare_mix`.
    const float hc_rms_scale = rsqrtf(hc_norm_sqr_sum / static_cast<float>(kNumRoutes * kHidden) +
                                      mix_args.hc_norm_eps);

    if constexpr (kSaveStats) {
        if (is_hc_output_lane)
            save_args.hc_output[token_idx * kNumHCOutputs + lane_idx] = hc_output;
        if (lane_idx == 0)
            save_args.hc_norm_sqr_sum[token_idx] = hc_norm_sqr_sum;
    }

    // Warp lanes map to [Pre routes | Post routes | Comb routes x routes | inactive].
    constexpr uint32_t kFirstCombLane = 2 * kNumRoutes;
    const bool is_pre_lane = lane_idx < kNumRoutes;
    const bool is_pre_or_post_lane = lane_idx < kFirstCombLane;
    const bool is_comb_lane = is_hc_output_lane and not is_pre_or_post_lane;
    float mix_value = 0.0f;
    if (is_hc_output_lane) {
        const uint32_t mix_scale_idx = is_pre_lane ? 0u : is_pre_or_post_lane ? 1u : 2u;
        const float affine_value = hc_output * hc_rms_scale * mix_args.scales[mix_scale_idx] + mix_args.bases[lane_idx];
        if (is_pre_or_post_lane) {
            const float sigmoid = math::fast_rcp(1.0f + __expf(-affine_value));
            mix_value = is_pre_lane ? sigmoid + mix_args.hc_pre_eps : sigmoid * mix_args.hc_post_scale;
        } else {
            mix_value = affine_value;
        }
    }
    __syncwarp();

    const auto sinkhorn_normalize = [&](float value) {
        // Comb logits occupy a row-major route x route region after Pre and Post.
        value = is_comb_lane ? value : 0.0f;
        const float row_max = math::warp_reduce_max<kNumRoutes>(value);
        value = __expf(value - row_max);
        float row_sum = math::warp_reduce_sum<kNumRoutes>(value);
        value = value * math::fast_rcp(row_sum) + mix_args.sinkhorn_eps;

        const auto get_col_sum = [](const float& element) {
            // For four routes, these XORs combine adjacent rows, then the two row pairs.
            float sum = element + __shfl_xor_sync(0xffffffff, element, kNumRoutes);
            sum += __shfl_xor_sync(0xffffffff, sum, 6 * kNumRoutes);
            return sum;
        };

        value *= math::fast_rcp(get_col_sum(value) + mix_args.sinkhorn_eps);
        #pragma unroll 1
        for (uint32_t iteration = 1; iteration < mix_args.num_sinkhorn_iters; ++ iteration) {
            row_sum = math::warp_reduce_sum<kNumRoutes>(value);
            value *= math::fast_rcp(row_sum + mix_args.sinkhorn_eps);
            value *= math::fast_rcp(get_col_sum(value) + mix_args.sinkhorn_eps);
        }
        return value;
    };

    const float normalized_comb = sinkhorn_normalize(mix_value);

    if (is_hc_output_lane) {
        const auto mix_output = is_pre_lane  ? mix_args.new_prev_mix :
                                is_comb_lane ? mix_args.new_comb_res_mix : mix_args.new_post_mix;
        const uint32_t mix_output_stride = is_comb_lane ? kNumRoutes * kNumRoutes : kNumRoutes;
        const uint32_t mix_output_idx = is_comb_lane ? lane_idx - kFirstCombLane : lane_idx & (kNumRoutes - 1);
        mix_output[token_idx * mix_output_stride + mix_output_idx] = is_comb_lane ? normalized_comb : mix_value;
    }
    __syncwarp();
}

// Reduce one token's split partials and produce its Mix coefficients.
template <uint32_t kHidden, uint32_t kNumSplits, bool kSaveStats = false>
CUTLASS_DEVICE void run_mix_task(const Workspace<kNumSplits>& workspace, uint32_t* gmem_split_barriers,
                                 const MixArgs& mix_args, const MixSaveArgs& save_args,
                                 const uint32_t& token_idx, const uint32_t& lane_idx) {
    const uint32_t m_block_idx = token_idx / BLOCK_M;
    const uint32_t row_idx = token_idx % BLOCK_M;
    sched::mega_mhc::Mix::wait(gmem_split_barriers, m_block_idx);

    // Reduce HC norm statistics and GEMM outputs across the split tasks.
    const bool is_hc_output_lane = lane_idx < kNumHCOutputs;
    const uint32_t first_task_idx = m_block_idx * kNumSplits;
    const auto hc_norm_sqr_sum_partials = workspace.get_hc_norm_sqr_sum_partial_ptr(first_task_idx);
    float hc_norm_sqr_sum = 0.0f;
    #pragma unroll
    for (uint32_t k_split_idx = lane_idx; k_split_idx < kNumSplits; k_split_idx += 32)
        hc_norm_sqr_sum += hc_norm_sqr_sum_partials[
            k_split_idx * kNumSqrSumPartialElementsPerTask + row_idx];
    hc_norm_sqr_sum = math::warp_reduce_sum(hc_norm_sqr_sum);

    const uint32_t safe_hc_output_idx = cute::min(lane_idx, kNumHCOutputs - 1);
    const auto gemm_partials = workspace.get_gemm_partial_ptr(first_task_idx);
    float hc_output = 0.0f;
    #pragma unroll
    for (uint32_t k_split_idx = 0; k_split_idx < kNumSplits; ++ k_split_idx)
        hc_output += gemm_partials[k_split_idx * kNumGemmPartialElementsPerTask +
                                   row_idx * kNumHCOutputs + safe_hc_output_idx];
    finish_mix<kHidden, kSaveStats>(hc_output, hc_norm_sqr_sum, mix_args, save_args, token_idx, lane_idx);
}

// Hidden elements handled by one lane of a norm pack.
constexpr uint32_t kHiddenPerNormLane = kHiddenPerNormPack / 32;
constexpr uint32_t kNumBF16PairsPerLane = sizeof(uint4) / sizeof(nv_bfloat162);
constexpr uint32_t kNumLanesPerSF = kHiddenPerSF / kHiddenPerNormLane;
constexpr uint32_t kNumSFWordsPerNormPack = kHiddenPerNormPack / kHiddenPerSFWord;
constexpr uint32_t kNumLanesPerSFWord = kHiddenPerSFWord / kHiddenPerNormLane;

// Shared normalization and FP8 output helpers.
CUTLASS_DEVICE nv_bfloat162 normalize_pair(const float2& input, const float2& weight, const float& scale) {
    return __float22bfloat162_rn(math::mul2(math::mul2(input, float2(scale, scale)), weight));
}

CUTLASS_DEVICE nv_bfloat162 normalize_pair(const nv_bfloat162& input, const nv_bfloat162& weight, const float& scale) {
    return normalize_pair(ptx::cvt_bf16x2_to_fp32x2(input), ptx::cvt_bf16x2_to_fp32x2(weight), scale);
}

template <uint32_t SF_BLOCK_M>
CUTLASS_DEVICE uint32_t get_shared_sf_row_idx(const uint32_t& token_idx) {
    // Mega MoE SF pages interleave four 32-row groups within each 128-row page.
    const uint32_t idx = token_idx % SF_BLOCK_M;
    return token_idx / SF_BLOCK_M * ((SF_BLOCK_M + 127u) & ~127u) +
           (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
}

template <bool kSwizzledPrimarySF>
CUTLASS_DEVICE int64_t primary_sf_token_offset(const NormArgs& norm_args, const uint32_t& token_idx) {
    if constexpr (kSwizzledPrimarySF)
        return (token_idx >> 7) * static_cast<uint32_t>(norm_args.y_primary_sf_stride_mtile) + (token_idx & 31u) * 4 + ((token_idx >> 5) & 3u);
    return token_idx * norm_args.y_primary_sf_stride_token;
}

CUTLASS_DEVICE uint32_t store_fp8_and_pack_sf(const NormArgs& norm_args, const uint64_t& output_offset,
                                              const uint4& values, const uint32_t& sf_exp) {
    const auto bf16x2 = reinterpret_cast<const nv_bfloat162*>(&values);
    // Splat the BF16 sf_inv into both packed halves
    const auto sf_inv = __bfloat162bfloat162(math::get_ue8m0_sf_inv<nv_bfloat16>(sf_exp));
    const uint2 fp8_values = {math::scale_bf16x2_into_fp8x4(bf16x2[0], bf16x2[1], sf_inv, sf_inv),
                              math::scale_bf16x2_into_fp8x4(bf16x2[2], bf16x2[3], sf_inv, sf_inv)};
    *reinterpret_cast<uint2*>(norm_args.y_fp8 + output_offset) = fp8_values;

    // Pack four 32-element SF groups from each 16-lane group into one int32.
    const uint32_t paired_sf = __byte_perm(sf_exp, __shfl_xor_sync(0xffffffff, sf_exp, kNumLanesPerSF), 0x1140);
    return __byte_perm(paired_sf, __shfl_xor_sync(0xffffffff, paired_sf, 2 * kNumLanesPerSF), 0x5410);
}

// Norm consumes materialized X1 and handles two tokens per task.
template <typename dtype_t>
struct NormPack {
    // Eight values per lane in the residual stream's dtype (FP32 or BF16).
    uint4 x1[kNumTokensPerNormTask][kHiddenPerNormLane * sizeof(dtype_t) / sizeof(uint4)];
};

// Per-lane norm weights, shared by every token pair (FP32 or BF16).
template <typename dtype_t>
struct NormWeight {
    uint4 word[kHiddenPerNormLane * sizeof(dtype_t) / sizeof(uint4)];
};

constexpr uint32_t kNumNormPrefetchPacks = 4;

template <uint32_t kHidden, bool kStoreBF16, bool kStoreFP8, uint32_t SF_BLOCK_M, uint32_t kNumSplits,
          uint32_t kNormPartitions, bool kStoreRho = false, typename dtype_t = nv_bfloat16,
          bool kSwizzledPrimarySF = false>
CUTLASS_DEVICE void run_norm_task(const Workspace<kNumSplits>& workspace, uint32_t* gmem_split_barriers,
                                  const NormArgs& norm_args, const MixSaveArgs& save_args,
                                  const uint32_t& task_idx, const uint32_t& lane_idx) {
    constexpr uint32_t kNumHiddenPacks = kHidden / kHiddenPerNormPack;
    // task_idx flattens [token pair, hidden-pack partition].
    const uint32_t partition_idx = task_idx % kNormPartitions;
    const uint32_t hidden_pack_begin = partition_idx * kNumHiddenPacks / kNormPartitions;
    const uint32_t hidden_pack_end = (partition_idx + 1) * kNumHiddenPacks / kNormPartitions;
    uint32_t m_idx = task_idx / kNormPartitions * kNumTokensPerNormTask;
    if constexpr (kSwizzledPrimarySF) {
        // A 32 B swizzled SF sector holds token pairs `p`, `p + 16`, `p + 32` and `p + 48` of a 128-token tile;
        // hand `p` and `p + 16` to the same CTA so each sector has two writers, as in the MN-major layout
        const uint32_t pair_idx = task_idx / kNormPartitions, pair_in_tile = pair_idx % 64;
        m_idx = (pair_idx / 64 * 64 + (pair_in_tile & 1) * 16 + (pair_in_tile >> 1 & 15) + (pair_in_tile >> 5) * 32) *
                kNumTokensPerNormTask;
        if (m_idx >= norm_args.num_tokens)
            return;
    }
    const uint32_t m_block_idx = m_idx / BLOCK_M;
    const bool has_second_token = m_idx + 1 < norm_args.num_tokens;
    uint2 shared_sf_row_indices = {};

    constexpr bool kInputFP32 = cute::is_same_v<dtype_t, float>;
    DG_STATIC_ASSERT(kInputFP32 or cute::is_same_v<dtype_t, nv_bfloat16>, "Invalid input data type");
    using InputPair = std::conditional_t<kInputFP32, float2, nv_bfloat162>;
    constexpr uint32_t kNumWords = kHiddenPerNormLane * sizeof(dtype_t) / sizeof(uint4);
    const auto input = static_cast<const dtype_t*>(norm_args.x1);
    const auto weights = static_cast<const dtype_t*>(norm_args.weight);

    sched::mega_mhc::Norm::wait(gmem_split_barriers, m_block_idx);
    const auto load_pack = [&](const uint64_t output_offset) {
        NormPack<dtype_t> pack;
        #pragma unroll
        for (uint32_t token_idx = 0; token_idx < kNumTokensPerNormTask; ++ token_idx) {
            const bool has_token = token_idx == 0 or has_second_token;
            const uint64_t token_offset = output_offset + (has_token ? token_idx * kHidden : 0);
            const auto input_ptr = reinterpret_cast<const uint4*>(input + token_offset);
            #pragma unroll
            for (uint32_t word_idx = 0; word_idx < kNumWords; ++ word_idx)
                pack.x1[token_idx][word_idx] = ptx::ld_evict_first(input_ptr + word_idx);
        }
        return pack;
    };
    const auto load_weight = [&](const uint32_t hidden_idx) {
        NormWeight<dtype_t> weight;
        const auto weight_ptr = reinterpret_cast<const uint4*>(weights + hidden_idx);
        #pragma unroll
        for (uint32_t word_idx = 0; word_idx < kNumWords; ++ word_idx)
            weight.word[word_idx] = weight_ptr[word_idx];
        return weight;
    };

    const auto load_rms_scales = [&]() {
        float x1_sqr_sum = 0.0f;
        if (lane_idx < kNumTokensPerNormTask and m_idx + lane_idx < norm_args.num_tokens) {
            const auto x1_sqr_sum_partials = workspace.get_x1_sqr_sum_partial_ptr(m_block_idx * kNumSplits);
            #pragma unroll
            for (uint32_t k_split_idx = 0; k_split_idx < kNumSplits; ++ k_split_idx)
                x1_sqr_sum += x1_sqr_sum_partials[k_split_idx * kNumSqrSumPartialElementsPerTask +
                                                  m_idx % BLOCK_M + lane_idx];
        }
        constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
        const float inv_rms = rsqrtf(x1_sqr_sum * kInvHidden + norm_args.eps);
        const float rms_scale = inv_rms * norm_args.scale;
        if constexpr (kStoreRho) {
            // One partition owns the row statistic; the other partitions recompute it unused.
            if (partition_idx == 0 and lane_idx < kNumTokensPerNormTask and m_idx + lane_idx < norm_args.num_tokens)
                save_args.rho[m_idx + lane_idx] = inv_rms;
        }
        if constexpr (SF_BLOCK_M > 0) {
            shared_sf_row_indices.x = get_shared_sf_row_idx<SF_BLOCK_M>(m_idx);
            shared_sf_row_indices.y = get_shared_sf_row_idx<SF_BLOCK_M>(m_idx + 1);
        }
        return float2{ptx::exchange(rms_scale, 0), ptx::exchange(rms_scale, 1)};
    };

    const auto process_pack = [&](const NormPack<dtype_t>& pack, const NormWeight<dtype_t>& weight,
                                  const uint32_t& hidden_pack_idx, const float2& rms_scales) {
        const uint32_t hidden_idx = hidden_pack_idx * kHiddenPerNormPack + lane_idx * kHiddenPerNormLane;
        const uint64_t output_offset = static_cast<uint64_t>(m_idx) * kHidden + hidden_idx;
        uint4 values[kNumTokensPerNormTask] = {};
        const auto output = reinterpret_cast<nv_bfloat162*>(values);
        const auto input_pairs = reinterpret_cast<const InputPair*>(pack.x1);
        const auto weight_pairs = reinterpret_cast<const InputPair*>(weight.word);
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumBF16PairsPerLane; ++ pair_idx) {
            output[pair_idx] = normalize_pair(input_pairs[pair_idx], weight_pairs[pair_idx], rms_scales.x);
            output[kNumBF16PairsPerLane + pair_idx] = normalize_pair(
                input_pairs[kNumBF16PairsPerLane + pair_idx], weight_pairs[pair_idx], rms_scales.y);
        }
        if constexpr (kStoreBF16) {
            *reinterpret_cast<uint4*>(norm_args.y_bf16 + output_offset) = values[0];
            if (has_second_token)
                *reinterpret_cast<uint4*>(norm_args.y_bf16 + output_offset + kHidden) = values[1];
        }
        if constexpr (kStoreFP8) {
            const auto values_pairs = reinterpret_cast<const nv_bfloat162(*)[4]>(values);
            // Pack both tokens' amaxes into one BF16 pair to share a single warp reduction
            const auto packed_amax = math::warp_reduce_max<kNumLanesPerSF>(nv_bfloat162(
                math::get_packed_bf16_amax(values_pairs[0]),
                has_second_token ? math::get_packed_bf16_amax(values_pairs[1]) : __ushort_as_bfloat16(0)));
            const uint2 sf_exponents = {math::get_ue8m0_sf_exp(packed_amax.x),
                                        math::get_ue8m0_sf_exp(packed_amax.y)};
            const uint32_t sf_word_idx = hidden_pack_idx * kNumSFWordsPerNormPack + lane_idx / kNumLanesPerSFWord;
            const uint32_t first_packed_sf = store_fp8_and_pack_sf(norm_args, output_offset, values[0], sf_exponents.x);
            if (lane_idx % kNumLanesPerSFWord == 0) {
                norm_args.y_primary_sf[primary_sf_token_offset<kSwizzledPrimarySF>(norm_args, m_idx) + sf_word_idx * norm_args.y_primary_sf_stride_word] = first_packed_sf;
                if constexpr (SF_BLOCK_M > 0)
                    norm_args.y_shared_sf[static_cast<int64_t>(sf_word_idx) * norm_args.y_shared_sf_stride_word + shared_sf_row_indices.x] = first_packed_sf;
            }
            if (has_second_token) {
                const uint32_t second_packed_sf = store_fp8_and_pack_sf(
                    norm_args, output_offset + kHidden, values[1], sf_exponents.y);
                if (lane_idx % kNumLanesPerSFWord == 0) {
                    // `m_idx` is even, so the swizzled row of `m_idx + 1` is the next 16 B row
                    norm_args.y_primary_sf[(kSwizzledPrimarySF ? primary_sf_token_offset<true>(norm_args, m_idx) + 4 : primary_sf_token_offset<false>(norm_args, m_idx + 1)) + sf_word_idx * norm_args.y_primary_sf_stride_word] = second_packed_sf;
                    if constexpr (SF_BLOCK_M > 0)
                        norm_args.y_shared_sf[static_cast<int64_t>(sf_word_idx) * norm_args.y_shared_sf_stride_word + shared_sf_row_indices.y] = second_packed_sf;
                }
            }
        }
    };

    const uint32_t first_hidden_idx = hidden_pack_begin * kHiddenPerNormPack + lane_idx * kHiddenPerNormLane;
    const uint64_t first_output_offset = static_cast<uint64_t>(m_idx) * kHidden + first_hidden_idx;
    constexpr bool kIsShortTask = not kInputFP32 and kNumHiddenPacks % kNormPartitions == 0 and
                                  kNumHiddenPacks / kNormPartitions <= kNumNormPrefetchPacks;
    if constexpr (kIsShortTask) {
        // Evenly divided short tasks are fully unrolled and keep a ring of packs in flight
        constexpr uint32_t kNumPacksPerTask = kNumHiddenPacks / kNormPartitions;
        NormPack<dtype_t> packs[kNumPacksPerTask];
        NormWeight<dtype_t> pack_weights[kNumPacksPerTask];
        #pragma unroll
        for (uint32_t i = 0; i < kNumPacksPerTask; ++ i) {
            packs[i] = load_pack(first_output_offset + i * kHiddenPerNormPack);
            pack_weights[i] = load_weight(first_hidden_idx + i * kHiddenPerNormPack);
        }
        const float2 rms_scales = load_rms_scales();
        #pragma unroll
        for (uint32_t i = 0; i < kNumPacksPerTask; ++ i)
            process_pack(packs[i], pack_weights[i], hidden_pack_begin + i, rms_scales);
    } else {
        // Keep current/next packs in registers and prefetch two ahead to hide the activation reread.
        // Both tokens share a weight pack. Prefetch weights two packs ahead for inference,
        // but only one ahead for FP32 training to limit register pressure.
        NormPack<dtype_t> pack, next_pack;
        NormWeight<dtype_t> weight, next_weight;
        pack = load_pack(first_output_offset);
        weight = load_weight(first_hidden_idx);
        if (hidden_pack_begin + 1 < hidden_pack_end) {
            next_pack = load_pack(first_output_offset + kHiddenPerNormPack);
            next_weight = load_weight(first_hidden_idx + kHiddenPerNormPack);
        }
        const float2 rms_scales = load_rms_scales();
        for (uint32_t hidden_pack_idx = hidden_pack_begin; hidden_pack_idx < hidden_pack_end; ++ hidden_pack_idx) {
            const uint32_t hidden_idx = hidden_pack_idx * kHiddenPerNormPack + lane_idx * kHiddenPerNormLane;
            const uint64_t output_offset = static_cast<uint64_t>(m_idx) * kHidden + hidden_idx;
            const bool has_prefetch = hidden_pack_idx + 2 < hidden_pack_end;
            NormPack<dtype_t> prefetch_pack;
            NormWeight<dtype_t> prefetch_weight;
            if (has_prefetch) {
                prefetch_pack = load_pack(output_offset + 2 * kHiddenPerNormPack);
                if constexpr (not kInputFP32)
                    prefetch_weight = load_weight(hidden_idx + 2 * kHiddenPerNormPack);
            }
            process_pack(pack, weight, hidden_pack_idx, rms_scales);
            if (hidden_pack_idx + 1 < hidden_pack_end) {
                pack = next_pack;
                weight = next_weight;
            }
            if (has_prefetch) {
                next_pack = prefetch_pack;
                if constexpr (kInputFP32)
                    next_weight = load_weight(hidden_idx + 2 * kHiddenPerNormPack);
                else
                    next_weight = prefetch_weight;
            }
        }
    }
}

template <uint32_t kHidden, uint32_t kNumSMs, uint32_t kNumRegisters, bool kStoreBF16, bool kStoreFP8,
          uint32_t SF_BLOCK_M, uint32_t kNumSplits, uint32_t kNormPartitions,
          bool kStoreRho = false, bool kSwizzledPrimarySF = false, typename smem_t>
CUTLASS_DEVICE void run_norm_worker(smem_t& smem, const Workspace<kNumSplits>& workspace,
                                    uint32_t* gmem_split_barriers,
                                    const NormArgs& norm_args, const MixSaveArgs& save_args,
                                    const uint32_t& lane_idx) {
    using raw_x_t = std::remove_all_extents_t<decltype(smem_t::x)>;
    DG_STATIC_ASSERT(cute::is_same_v<raw_x_t, float> or cute::is_same_v<raw_x_t, nv_bfloat16> or
                     cute::is_same_v<raw_x_t, nv_bfloat162>,
                     "Invalid shared X element type");
    using dtype_t = std::conditional_t<cute::is_same_v<raw_x_t, float>, float, nv_bfloat16>;
    constexpr uint32_t kNumTasksPerGridWave = kNumSMs * kNumWarpsPerWG;
    // The swizzled SF permutes token pairs within each 128-token tile, so it covers whole tiles
    const uint32_t num_token_pairs = kSwizzledPrimarySF ? math::ceil_div(norm_args.num_tokens, 128u) * (128 / kNumTokensPerNormTask) :
                                     math::ceil_div(norm_args.num_tokens, kNumTokensPerNormTask);
    const uint32_t num_tasks = num_token_pairs * kNormPartitions;
    const uint32_t cta_task_base = blockIdx.x * kNumWarpsPerWG;
    if (cta_task_base >= num_tasks)
        return;

    cutlass::arch::warpgroup_reg_alloc<kNumRegisters>();
    while (true) {
        uint32_t task_ticket;
        // The Norm worker control flow is warp-uniform, so lane 0 always takes the ticket
        if (lane_idx == 0)
            task_ticket = atomicAdd(&smem.next_norm_task_ticket, 1u);
        task_ticket = ptx::exchange(task_ticket, 0);
        // Preserve the four CTA-local warp residue classes, then advance by one grid-wide worker wave
        const uint32_t task_idx = cta_task_base + task_ticket % kNumWarpsPerWG +
                                  task_ticket / kNumWarpsPerWG * kNumTasksPerGridWave;
        if (task_idx >= num_tasks)
            return;
        run_norm_task<kHidden, kStoreBF16, kStoreFP8, SF_BLOCK_M, kNumSplits, kNormPartitions, kStoreRho, dtype_t,
                      kSwizzledPrimarySF>(
            workspace, gmem_split_barriers, norm_args, save_args, task_idx, lane_idx);
    }
}

// In-CTA Norm: normalize the X1 slice that this CTA's Post workers left in shared memory for one task.
// X1 tiles are `[num_k_blocks][BLOCK_M x BLOCK_K]` BF16 with the Post 128B swizzle; each warp owns 16 rows,
// and each lane holds 8 contiguous hidden elements (four lanes per FP8 scaling group).
template <uint32_t kHidden, bool kStoreBF16, bool kStoreFP8, uint32_t SF_BLOCK_M, bool kSwizzledPrimarySF,
          uint32_t kNumSplits>
CUTLASS_DEVICE void run_in_cta_norm_task(const Workspace<kNumSplits>& workspace, uint32_t* gmem_split_barriers,
                                         const NormArgs& norm_args, nv_bfloat162* x1_tiles, const nv_bfloat16* smem_weight,
                                         const void* tensor_map_y_bf16, const uint32_t& barrier_idx,
                                         const uint32_t& m_block_idx, const uint32_t& k_begin,
                                         const uint32_t& num_k_blocks,
                                         const uint32_t& warp_idx_in_wg, const uint32_t& lane_idx) {
    constexpr uint32_t kNumRowsPerWarp = BLOCK_M / kNumWarpsPerWG;
    constexpr uint32_t kNumLanesPerRow = BLOCK_K / kHiddenPerNormLane;
    constexpr uint32_t kNumRowsPerStep = 32 / kNumLanesPerRow;
    constexpr uint32_t kNumPairsPerTile = BLOCK_M * BLOCK_K / 2;
    DG_STATIC_ASSERT(kNumRowsPerWarp <= 32 and kNumRowsPerWarp % kNumRowsPerStep == 0, "Invalid in-CTA Norm geometry");
    DG_STATIC_ASSERT(kNumLanesPerRow % kNumLanesPerSF == 0, "Scaling groups must not span rows");

    sched::mega_mhc::InCTANorm::wait(gmem_split_barriers, m_block_idx);

    // Row statistics from every split, summed in split order like the global Norm path
    const uint32_t first_row_idx = warp_idx_in_wg * kNumRowsPerWarp;
    float x1_sqr_sum = 0.0f;
    if (lane_idx < kNumRowsPerWarp) {
        const auto x1_sqr_sum_partials = workspace.get_x1_sqr_sum_partial_ptr(m_block_idx * kNumSplits);
        #pragma unroll
        for (uint32_t k_split_idx = 0; k_split_idx < kNumSplits; ++ k_split_idx)
            x1_sqr_sum += x1_sqr_sum_partials[k_split_idx * kNumSqrSumPartialElementsPerTask + first_row_idx + lane_idx];
    }
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
    const float rms_scale = rsqrtf(x1_sqr_sum * kInvHidden + norm_args.eps) * norm_args.scale;

    const uint32_t chunk_idx = lane_idx % kNumLanesPerRow;
    const uint32_t row_in_step = lane_idx / kNumLanesPerRow;
    // SF halves of an even k-block wait for the odd one, so a word inside the task is stored once
    uint32_t pending_sf_halves[kNumRowsPerWarp / kNumRowsPerStep] = {};
    #pragma unroll 1
    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx) {
        const uint32_t hidden_idx = k_begin + k_block_idx * BLOCK_K + chunk_idx * kHiddenPerNormLane;
        const uint4 weight = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_weight + hidden_idx));
        const auto weight_pairs = reinterpret_cast<const nv_bfloat162*>(&weight);
        const auto tile = x1_tiles + k_block_idx * kNumPairsPerTile;

        #pragma unroll
        for (uint32_t step = 0; step < kNumRowsPerWarp / kNumRowsPerStep; ++ step) {
            const uint32_t row_idx = first_row_idx + step * kNumRowsPerStep + row_in_step;
            const uint32_t token_idx = m_block_idx * BLOCK_M + row_idx;
            const bool is_valid_token = token_idx < norm_args.num_tokens;
            const float row_rms_scale = ptx::exchange(rms_scale, row_idx - first_row_idx);

            const auto tile_chunk = reinterpret_cast<uint4*>(tile + get_swizzled_bf16x2_offset(row_idx, chunk_idx * kNumBF16PairsPerLane));
            const uint4 x1 = *tile_chunk;
            const auto x1_pairs = reinterpret_cast<const nv_bfloat162*>(&x1);
            uint4 values;
            const auto output = reinterpret_cast<nv_bfloat162*>(&values);
            #pragma unroll
            for (uint32_t pair_idx = 0; pair_idx < kNumBF16PairsPerLane; ++ pair_idx)
                output[pair_idx] = normalize_pair(x1_pairs[pair_idx], weight_pairs[pair_idx], row_rms_scale);

            const uint64_t output_offset = static_cast<uint64_t>(token_idx) * kHidden + hidden_idx;
            // BF16 output replaces X1 in place and leaves through one TMA store per tile
            if constexpr (kStoreBF16)
                *tile_chunk = values;
            if constexpr (kStoreFP8) {
                const nv_bfloat16 lane_amax = math::get_packed_bf16_amax(reinterpret_cast<const nv_bfloat162(&)[4]>(values));
                const nv_bfloat16 amax = math::warp_reduce_max<kNumLanesPerSF>(nv_bfloat162(lane_amax, lane_amax)).x;
                const uint32_t sf_exp = math::get_ue8m0_sf_exp(amax);
                const auto sf_inv = __bfloat162bfloat162(math::get_ue8m0_sf_inv<nv_bfloat16>(sf_exp));
                const uint2 fp8_values = {math::scale_bf16x2_into_fp8x4(output[0], output[1], sf_inv, sf_inv),
                                          math::scale_bf16x2_into_fp8x4(output[2], output[3], sf_inv, sf_inv)};
                if (is_valid_token)
                    *reinterpret_cast<uint2*>(norm_args.y_fp8 + output_offset) = fp8_values;
                // A k-block holds two whole scaling groups (one half of an SF word), stored as one 16-bit value
                const uint32_t next_sf_exp = __shfl_down_sync(0xffffffff, sf_exp, kNumLanesPerSF);
                const uint32_t sf_group_idx = hidden_idx / kHiddenPerSF;
                const uint32_t sf_word_idx = sf_group_idx / (kHiddenPerSFWord / kHiddenPerSF);
                const uint32_t sf_half_idx = sf_group_idx % (kHiddenPerSFWord / kHiddenPerSF) / 2;
                const uint32_t sf_half = (sf_exp & 0xffu) | ((next_sf_exp & 0xffu) << 8);
                const bool is_word_start_pending = sf_half_idx == 0 and k_block_idx + 1 < num_k_blocks;
                const bool has_pending_low_half = sf_half_idx == 1 and k_block_idx > 0;
                if (is_valid_token and chunk_idx == 0 and not is_word_start_pending) {
                    const auto store_sf = [&](uint32_t* sf_word_ptr) {
                        if (has_pending_low_half)
                            *sf_word_ptr = pending_sf_halves[step] | (sf_half << 16);
                        else
                            reinterpret_cast<uint16_t*>(sf_word_ptr)[sf_half_idx] = static_cast<uint16_t>(sf_half);
                    };
                    if constexpr (SF_BLOCK_M > 0) {
                        store_sf(norm_args.y_primary_sf + primary_sf_token_offset<false>(norm_args, token_idx) +
                                 sf_word_idx * norm_args.y_primary_sf_stride_word);
                        store_sf(norm_args.y_shared_sf + get_shared_sf_row_idx<SF_BLOCK_M>(token_idx) +
                                 static_cast<int64_t>(sf_word_idx) * norm_args.y_shared_sf_stride_word);
                    } else {
                        store_sf(norm_args.y_primary_sf + primary_sf_token_offset<kSwizzledPrimarySF>(norm_args, token_idx) +
                                 sf_word_idx * norm_args.y_primary_sf_stride_word);
                    }
                }
                pending_sf_halves[step] = sf_half;
            }
        }
    }
    if constexpr (kStoreBF16)
        cute::tma_store_fence();
    // Every warp is done with the X1 tiles before warp 0 stores or releases them
    cutlass::arch::NamedBarrier::sync(kNumWarpsPerWG * 32, barrier_idx);
    if constexpr (kStoreBF16) {
        if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx)
                ptx::tma_store_2d(tensor_map_y_bf16, x1_tiles + k_block_idx * kNumPairsPerTile,
                                  k_begin + k_block_idx * BLOCK_K, m_block_idx * BLOCK_M);
            cute::tma_store_arrive();
            cute::tma_store_wait<0>();
        }
        __syncwarp();
    }
}

} // namespace deep_gemm::epilogue::mega_mhc
