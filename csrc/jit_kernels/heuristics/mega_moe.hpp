#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <format>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_jit/utils/env.hpp>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "sm100.hpp"

namespace deep_gemm {

static std::string to_mainloop_name(const MegaMoEMainloop& mainloop) {
    switch (mainloop) {
        case MegaMoEMainloop::Default:          return "MegaMoEMainloop::Default";
        case MegaMoEMainloop::SM107PackedK64:   return "MegaMoEMainloop::SM107PackedK64";
        case MegaMoEMainloop::SM103UltraK96:    return "MegaMoEMainloop::SM103UltraK96";
        case MegaMoEMainloop::SM107K128:        return "MegaMoEMainloop::SM107K128";
    }
    DG_HOST_UNREACHABLE("Unknown mainloop");
}

static std::string to_dispatch_mode_name(const MegaMoEDispatchMode& mode) {
    switch (mode) {
        case MegaMoEDispatchMode::General:      return "MegaMoEDispatchMode::General";
        case MegaMoEDispatchMode::SingleRound:  return "MegaMoEDispatchMode::SingleRound";
        case MegaMoEDispatchMode::MultiRound:   return "MegaMoEDispatchMode::MultiRound";
    }
    DG_HOST_UNREACHABLE("Unknown dispatch mode");
}

struct MegaMoEConfig {
    // Block tiling
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m_l1, store_block_m_l2;

    // SF block sizes (UTCCP 128-aligned)
    int sf_block_m, sf_block_n;
    // SF granularity along K
    int gran_k;

    // Ring capacity and SF ring token count
    int num_ring_tokens;
    int num_sf_ring_tokens;

    // Swizzle modes for TMA descriptors
    int swizzle_acts_mode, swizzle_weights_mode;

    // Pipeline stages and shared memory
    int num_stages, smem_size;

    // Thread layout
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;

    // Dispatch pull config
    int num_bytes_per_pull;
    int num_pull_tokens;

    // MMA mainloop and dispatch pull (`get_mega_moe_arch_policy`)
    MegaMoEMainloop mainloop;
    bool use_simt_pull;

    // L1 tasks claimed one L2 wave ahead of the L2 tasks, no warmup waves (`get_mega_moe_config`)
    bool use_l1_lead;

    // Non-blocking L1 -> L2 readiness release
    bool use_async_l2_release;

    // Small-B tail-SM fast dispatch
    MegaMoEDispatchMode dispatch_mode;

    // Opt-in small-B in-kernel v4.bf16x2 combine (`DG_MEGA_MOE_IN_KERNEL_COMBINE=1`)
    bool allow_atomic_peers;
    bool use_in_kernel_combine;

    // Shared-expert L2 tasks scheduled after the routed tasks on small decode tiles
    bool shared_l2_last;
    // Activation stages of a separate activation ring (0 = one ring shared with the weights, `num_stages` deep)
    int num_split_act_stages;
    // Sentinel combine next to shared experts. Changes what ranks send each other: equal on every rank
    bool shared_sentinel;
    // This launch combines by sentinel rows next to shared experts (up to `kMaxSharedSentinelTokens` tokens)
    bool use_shared_sentinel;
    // Publish decode routes before the 2-CTA cluster sync next to shared experts
    bool early_dispatch;
    // Fence-free lossless sentinel sender-push capability (equal on every rank)
    bool sender_push;

    friend std::ostream& operator << (std::ostream& os, const MegaMoEConfig& config) {
        os << "MegaMoEConfig("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", load_block_m=" << config.load_block_m << ", load_block_n=" << config.load_block_n
           << ", store_block_m_l1=" << config.store_block_m_l1 << ", store_block_m_l2=" << config.store_block_m_l2
           << ", sf_block_m=" << config.sf_block_m << ", sf_block_n=" << config.sf_block_n
           << ", gran_k=" << config.gran_k
           << ", num_ring_tokens=" << config.num_ring_tokens
           << ", num_sf_ring_tokens=" << config.num_sf_ring_tokens
           << ", swizzle_acts_mode=" << config.swizzle_acts_mode << ", swizzle_weights_mode=" << config.swizzle_weights_mode
           << ", num_stages=" << config.num_stages << ", num_split_act_stages=" << config.num_split_act_stages
           << ", shared_sentinel=" << config.shared_sentinel
           << ", use_shared_sentinel=" << config.use_shared_sentinel
           << ", early_dispatch=" << config.early_dispatch
           << ", sender_push=" << config.sender_push << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads
           << ", num_bytes_per_pull=" << config.num_bytes_per_pull << ", num_pull_tokens=" << config.num_pull_tokens
           << ", mainloop=" << to_mainloop_name(config.mainloop)
           << ", use_simt_pull=" << config.use_simt_pull
           << ", use_l1_lead=" << config.use_l1_lead
           << ", use_async_l2_release=" << config.use_async_l2_release
           << ", dispatch_mode=" << to_dispatch_mode_name(config.dispatch_mode)
           << ", allow_atomic_peers=" << config.allow_atomic_peers
           << ", use_in_kernel_combine=" << config.use_in_kernel_combine
           << ", shared_l2_last=" << config.shared_l2_last << ")";
        return os;
    }
};

static bool is_mma_with_sf(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::MXFP8FP4 or mma_kind == MmaKind::MXFP4 or mma_kind == MmaKind::NVFP4;
}

struct MegaMoEConfigParams {
    int num_ranks;
    int num_experts;
    int num_experts_per_rank;
    int num_max_tokens_per_rank;
    int num_tokens;
    int num_topk;
    int hidden;
    int intermediate_hidden;
    int num_ring_tokens;
    int num_sf_ring_tokens = 0;
    MmaKind mma_kind;
    std::optional<int64_t> global_num_tokens = std::nullopt;
    bool fp4_weights = false;
    int gran_k = 32;
    bool has_shared = false;
    int num_shared_experts = 0;
    bool is_gated = true;
    bool use_fp8_combine = false;
    bool with_post_expert_norm = false;
    bool allow_in_kernel_combine = false;
    bool native_weight_layout = false;
};

// Architecture-specific MegaMoE policy (SM100 / SM103 / SM107)
// What the arch picks once the tile is known: the MMA mainloop, its store tiles, the dispatch pull, and the SMEM budget that
// pull allows. `DG_MEGA_MOE_SIMT_PULL=0/1` overrides the arch default, and `DG_MEGA_MOE_SM107_K64=0`,
// `DG_MEGA_MOE_SM107_K128=0` and `DG_MEGA_MOE_SM103_K96=0` disable the arch mainloops.
struct MegaMoEArchPolicy {
    MegaMoEMainloop mainloop;
    int store_block_m_l1, store_block_m_l2;
    bool use_simt_pull;
    int smem_capacity;
};

struct MegaMoETileParams {
    int block_m, block_k;
    int store_block_m_l1, store_block_m_l2;
    int num_token_bytes, num_bytes_per_pull;
    bool has_tile_override;
};

static MegaMoEArchPolicy get_mega_moe_arch_policy(
    const SM10xArch& arch, const MegaMoEConfigParams& cfg, const MegaMoETileParams& tile) {
    const auto use = [&](const MegaMoEMainloop& mainloop, const char* disable_env) {
        return is_mega_moe_mainloop_valid(
                   mainloop, arch, cfg.mma_kind, cfg.fp4_weights, tile.block_m, tile.block_k, cfg.gran_k) and
               deep_jit::get_env<int>(disable_env, 1) != 0;
    };
    const bool can_simt_pull = is_mma_with_sf(cfg.mma_kind) and tile.num_token_bytes % 512 == 0;
    const int simt_pull_env = deep_jit::get_env<int>("DG_MEGA_MOE_SIMT_PULL", -1);
    const auto simt_pull = [&](const bool& by_default) {
        return can_simt_pull and (simt_pull_env >= 0 ? simt_pull_env != 0 : by_default);
    };
    switch (arch) {
        case SM10xArch::SM107: {
            const bool packed_tile = tile.block_k == 128 or (cfg.native_weight_layout and not cfg.has_shared);
            const auto mainloop = packed_tile and use(MegaMoEMainloop::SM107PackedK64, "DG_MEGA_MOE_SM107_K64") ? MegaMoEMainloop::SM107PackedK64 :
                                  use(MegaMoEMainloop::SM107K128, "DG_MEGA_MOE_SM107_K128") ? MegaMoEMainloop::SM107K128 :
                                  MegaMoEMainloop::Default;
            // Packed FP4 weight stages fit the normal SMEM budget and take the SIMT pull. The TMA pull gets oversized SMEM,
            // which shrinks L1 to 8 KiB: too small for the SIMT pull's in-flight remote loads (5 KB per warp at hidden 5120)
            const bool use_simt_pull = simt_pull(uses_packed_fp4_weights(mainloop) or cfg.mma_kind != MmaKind::MXFP8FP4);
            int smem_capacity = SM100ArchSpec::smem_capacity;
#if CUDA_VERSION >= 13040
            // Oversized SMEM (328 KiB) shrinks SM107 L1 cache to 8 KiB, hurting BF16's dispatch/combine
            // and local spill traffic while normal SMEM (228 KiB) already fits 6-10 pipeline stages.
            if (not use_simt_pull and cfg.mma_kind != MmaKind::BF16 and tile.block_m != 240)
                smem_capacity = SM107ArchSpec::oversized_smem_capacity;
#endif
            // 32/16-row store tiles at BM 256 keep 5 stages, and 32-row store tiles at BF16 BM 192 recover a 7th stage
            // inside the normal 228 KiB SMEM budget for wide hidden dims (not with a `DG_MEGA_MOE_TILES` override).
            const bool bm256_stores = tile.block_m == 256 and not tile.has_tile_override;
            const bool bf16_bm192_stores = cfg.mma_kind == MmaKind::BF16 and tile.block_m == 192 and not tile.has_tile_override;
            const int eff_store_l1 = bm256_stores ? 32 : bf16_bm192_stores ? 32 : tile.store_block_m_l1;
            const int eff_store_l2 = bm256_stores ? 16 : bf16_bm192_stores ? 32 : tile.store_block_m_l2;
            return {mainloop, eff_store_l1, eff_store_l2, use_simt_pull, smem_capacity};
        }
        case SM10xArch::SM103: {
            const bool use_k96 = use(MegaMoEMainloop::SM103UltraK96, "DG_MEGA_MOE_SM103_K96");
            // Smaller store tiles recover pipeline stages without a `DG_MEGA_MOE_TILES` override:
            // K=96 BM=192 -> 32/8 (6 stages), NVFP4 BM=240 -> 24/8, MXFP8FP4 BM=64 -> 8/8,
            // MXFP8FP4 BM=128 with shared experts -> 16/8 with the SIMT pull,
            // and non-gated MXFP8FP4 BM=192 with wide pulls (>= 6 KiB) -> 32/16 (6 stages at H=8192).
            // Wide MXFP8FP4 SIMT pull (H > 4096) takes 128 dispatch regs (leaving 168 epilogue regs), so gate to
            // 4-chunk-aligned hidden sizes (`hidden % 1024/2048`), plus H=5120 (measured spill-free in 2-chunk FP8 combine).
            const bool can_mxfp8fp4_simt_pull =
                cfg.num_experts_per_rank <= 64 and tile.num_token_bytes <= 8192 and
                (cfg.hidden <= 4096 or cfg.hidden == 5120 or
                 cfg.hidden % (cfg.use_fp8_combine ? 2048 : 1024) == 0);
            const bool bm128_simt_cand = cfg.mma_kind == MmaKind::MXFP8FP4 and cfg.fp4_weights and
                not cfg.use_fp8_combine and cfg.num_experts_per_rank <= 64 and
                tile.block_m == 128 and cfg.has_shared and not tile.has_tile_override;
            const bool use_simt = simt_pull(
                (cfg.mma_kind == MmaKind::NVFP4 and tile.block_m <= 128) or
                (cfg.mma_kind == MmaKind::MXFP8FP4 and (tile.block_m <= 64 or bm128_simt_cand) and can_mxfp8fp4_simt_pull));
            const bool bm128_simt = bm128_simt_cand and use_simt;
            int eff_store_l1 = tile.store_block_m_l1, eff_store_l2 = tile.store_block_m_l2;
            if (not tile.has_tile_override) {
                if (use_k96 and tile.block_m == 192) {
                    eff_store_l1 = 32, eff_store_l2 = 8;
                } else if (cfg.mma_kind == MmaKind::NVFP4 and tile.block_m == 240) {
                    eff_store_l1 = 24, eff_store_l2 = 8;
                } else if (cfg.mma_kind == MmaKind::MXFP8FP4) {
                    if (tile.block_m == 64) {
                        eff_store_l1 = 8, eff_store_l2 = 8;
                    } else if (bm128_simt) {
                        eff_store_l1 = 16, eff_store_l2 = 8;
                    } else if (tile.block_m == 192 and not cfg.is_gated and tile.num_bytes_per_pull >= 6144) {
                        eff_store_l1 = 32, eff_store_l2 = 16;
                    }
                }
            }
            return {use_k96 ? MegaMoEMainloop::SM103UltraK96 : MegaMoEMainloop::Default,
                    eff_store_l1, eff_store_l2,
                    use_simt, SM100ArchSpec::smem_capacity};
        }
        case SM10xArch::SM100:
            return {MegaMoEMainloop::Default, tile.store_block_m_l1, tile.store_block_m_l2,
                    simt_pull(false), SM100ArchSpec::smem_capacity};
    }
    DG_HOST_UNREACHABLE("Unknown SM10x arch");
}

// 256-row tiles need more than 512 tensor memory columns, i.e. SM107's exclusive allocation; NVFP4 only
static bool can_use_block_m_256(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::NVFP4 and get_sm10x_arch() == SM10xArch::SM107;
}

static std::optional<int> get_smem_mode_for_mega_moe(const int& smem_size) {
#if CUDA_VERSION >= 13040
    if (smem_size > SM100ArchSpec::smem_capacity)
        return CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY;
#endif
    return std::nullopt;
}

// Locality domains are read per physical SM, so a grid smaller than the GPU stays correct
static int get_num_sms_for_mega_moe() {
    const auto num_sms = runtime->get_num_sms();
    DG_HOST_ASSERT(num_sms > 0 and num_sms % 2 == 0 and num_sms <= jit->device.get_num_sms());
    return num_sms;
}

static MmaKind parse_mma_kind(const std::string& mma_type_str) {
    if (mma_type_str == "bf16xbf16")
        return MmaKind::BF16;
    if (mma_type_str == "fp8xfp4" or mma_type_str == "fp8xfp8")
        return MmaKind::MXFP8FP4;
    if (mma_type_str == "mxf4xmxf4")
        return MmaKind::MXFP4;
    DG_HOST_ASSERT(mma_type_str == "nvfp4xnvfp4");
    return MmaKind::NVFP4;
}

static std::string to_mma_type_string(const MmaKind& mma_kind) {
    switch (mma_kind) {
        case MmaKind::BF16:     return "bf16xbf16";
        case MmaKind::MXFP8FP4: return "fp8xfp4";
        case MmaKind::MXFP4:    return "mxf4xmxf4";
        case MmaKind::NVFP4:    return "nvfp4xnvfp4";
    }
    DG_HOST_UNREACHABLE("Unknown MMA kind");
}

static std::string to_mma_kind_name(const MmaKind& mma_kind) {
    switch (mma_kind) {
        case MmaKind::BF16:     return "MmaKind::BF16";
        case MmaKind::MXFP8FP4: return "MmaKind::MXFP8FP4";
        case MmaKind::MXFP4:    return "MmaKind::MXFP4";
        case MmaKind::NVFP4:    return "MmaKind::NVFP4";
    }
    DG_HOST_UNREACHABLE("Unknown MMA kind");
}

static MegaMoEActivation parse_activation(const std::string& activation_str) {
    if (activation_str == "swiglu")
        return MegaMoEActivation::SwiGLU;
    if (activation_str == "swigluoai")
        return MegaMoEActivation::SwiGLUOAI;
    if (activation_str == "situ")
        return MegaMoEActivation::SiTU;
    if (activation_str == "powlu_3p5")
        return MegaMoEActivation::PowLU3p5;
    if (activation_str == "relu2")
        return MegaMoEActivation::ReLU2;
    DG_HOST_UNREACHABLE("Unsupported MegaMoE activation: `" + activation_str + "`");
}

static std::string to_activation_name(const MegaMoEActivation& activation) {
    switch (activation) {
        case MegaMoEActivation::SwiGLU:     return "MegaMoEActivation::SwiGLU";
        case MegaMoEActivation::SwiGLUOAI:  return "MegaMoEActivation::SwiGLUOAI";
        case MegaMoEActivation::SiTU:       return "MegaMoEActivation::SiTU";
        case MegaMoEActivation::PowLU3p5:   return "MegaMoEActivation::PowLU3p5";
        case MegaMoEActivation::ReLU2:      return "MegaMoEActivation::ReLU2";
    }
    DG_HOST_UNREACHABLE("Unknown activation");
}

static MegaMoEWeightLayout parse_weight_layout(const std::string& weight_layout_str) {
    if (weight_layout_str == "gate_up_block8" or weight_layout_str == "megamoe")
        return MegaMoEWeightLayout::GateUpBlock8;
    if (weight_layout_str == "row_shuffled" or weight_layout_str == "trtllm")
        return MegaMoEWeightLayout::RowShuffled;
    if (weight_layout_str == "gate_up_interleaved")
        return MegaMoEWeightLayout::GateUpInterleaved;
    if (weight_layout_str == "gate_up_concat")
        return MegaMoEWeightLayout::GateUpConcat;
    DG_HOST_ASSERT(weight_layout_str == "up_gate_block16");
    return MegaMoEWeightLayout::UpGateBlock16;
}

static std::string to_weight_layout_name(const MegaMoEWeightLayout& weight_layout) {
    switch (weight_layout) {
        case MegaMoEWeightLayout::GateUpBlock8:         return "MegaMoEWeightLayout::GateUpBlock8";
        case MegaMoEWeightLayout::RowShuffled:          return "MegaMoEWeightLayout::RowShuffled";
        case MegaMoEWeightLayout::GateUpInterleaved:    return "MegaMoEWeightLayout::GateUpInterleaved";
        case MegaMoEWeightLayout::UpGateBlock16:        return "MegaMoEWeightLayout::UpGateBlock16";
        case MegaMoEWeightLayout::GateUpConcat:         return "MegaMoEWeightLayout::GateUpConcat";
    }
    DG_HOST_UNREACHABLE("Unknown weight layout");
}

static bool is_mxf4_mma_kind(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::MXFP4;
}

static bool is_nvfp4_mma_kind(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::NVFP4;
}

// SM103 FP8 x FP4 (BF16 combine) launches with shared experts move from 64-row to 128-row decode tiles once experts average 24 rows.
// The shared scale layout depends on the tile, so the block query must apply the same rule
static bool allow_wide_decode_block_m_for_mega_moe(
    const int& num_ranks, const int& num_experts, const MmaKind& mma_kind,
    const bool& fp4_weights, const bool& use_fp8_combine) {
    return mma_kind == MmaKind::MXFP8FP4 and fp4_weights and not use_fp8_combine and
        get_sm10x_arch() == SM10xArch::SM103 and num_experts / num_ranks <= 64;
}

static std::tuple<int, int, int, int, int, int> get_block_config_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens,
    const MmaKind& mma_kind,
    const std::optional<int64_t>& global_num_tokens,
    const bool& allow_large_block_m = false,
    const bool& allow_small_decode_block_m = false,
    const bool& allow_wide_decode_block_m = false) {
    // Experts receive tokens from every rank, so an idle or lightly loaded rank still computes remote load.
    // Without a caller hint, assume all ranks match the local count.
    DG_HOST_ASSERT(not global_num_tokens.has_value() or
                   (*global_num_tokens >= 0 and
                    *global_num_tokens <= static_cast<int64_t>(num_max_tokens_per_rank) * num_ranks));
    const float num_total_tokens = global_num_tokens.has_value() ?
        static_cast<float>(*global_num_tokens) : static_cast<float>(num_tokens) * num_ranks;

    // Expected tokens per expert, plus a routing dispersion margin for the tile choice:
    // multi-block prefill loads exhibit super-Poisson expert skew across prompts, where a 3-sigma
    // margin avoids spilling hot experts into an extra M block (and reloading their weight tiles).
    const float num_expected_tokens = num_total_tokens * num_topk / num_experts;
    const float sigma_mult = num_expected_tokens >= 240.0f ? 3.0f : 1.0f;
    const float num_covered_tokens = num_expected_tokens + sigma_mult * std::sqrt(num_expected_tokens);

    // Every M block costs roughly 128 extra rows (its tasks reload the weight tiles), so use the fewest blocks
    // per expert and the smallest tile covering them: one block up to 192 rows, then blocks of up to 240 rows
    // (NVFP4 caps them at 192 rows). A single 240-row block per expert only pays off with many local experts
    // (about 14 or more blocks per rank).
    // Start with 64 rows for decode to avoid splitting hot experts over
    // several M blocks. At most two expected tokens use 16 rows.
    int block_m = num_expected_tokens <= 2 ? 16 : 64;
    // FP8 x FP4 decode benefits from smaller activation tiles without shared
    // experts (or on SM107). Keep 64-row tiles for SM100/SM103 shared-expert
    // launches and shared scale layout queries.
    if (mma_kind == MmaKind::MXFP8FP4 and layout::is_sentinel_shape(num_ranks, num_topk) and
        num_tokens <= layout::kMaxFastDispatchTokens and num_expected_tokens > 2 and num_expected_tokens <= 16 and
        (allow_small_decode_block_m or get_sm10x_arch() == SM10xArch::SM107))
        block_m = num_expected_tokens <= 4 ? 16 : 32;
    if (num_expected_tokens > 24) {
        int num_blocks = static_cast<int>(std::ceil(num_covered_tokens / 240));
        if (num_blocks == 1 and num_covered_tokens > 192 and num_experts / num_ranks < 14)
            num_blocks = 2;
        for (const int& candidate: {64, 128, 192, 240}) {
            block_m = candidate;
            if (num_blocks * candidate >= num_covered_tokens)
                break;
        }
        // Fit moderate skew in a single tile without paying for 128 rows.
        if (mma_kind == MmaKind::MXFP8FP4 and layout::can_use_extended_sentinel(num_ranks, num_topk) and
            num_tokens <= layout::kMaxExtendedDispatchTokens and block_m == 128 and
            num_covered_tokens <= 96 and get_sm10x_arch() == SM10xArch::SM107)
            block_m = 96;
        // NVFP4: 192-row tiles measured faster than 240-row tiles at uniform and skewed routing,
        // including loads where they need more M blocks
        if (mma_kind == MmaKind::NVFP4)
            block_m = std::min(block_m, 192);
        // SM103 NVFP4: 240-row tiles (fewer weight reloads) win once experts average 640 rows
        if (allow_large_block_m and mma_kind == MmaKind::NVFP4 and get_sm10x_arch() == SM10xArch::SM103 and
                num_expected_tokens >= 640)
            block_m = 240;
        // SM107 NVFP4: 256-row tiles (more MMA work per stage handshake) win once experts average 256 rows
        if (allow_large_block_m and can_use_block_m_256(mma_kind) and num_expected_tokens >= 256)
            block_m = 256;
    }
    // SM103 FP8 x FP4: 128-row tiles (16/8 stores, SIMT pull, split rings) beat 64-row tiles once experts average 24 rows:
    // hot experts take half the M blocks, and `get_block_m_for_mega_moe` shares the same rule
    if (allow_wide_decode_block_m and block_m == 64 and num_expected_tokens >= 24.0f)
        block_m = 128;

    // Must divide `WG_BLOCK_M` (= block_m / 2), which pins each arm: 240 -> 120 and
    // 128 -> 64 cannot take 48, 192 -> 96 can and halves its store iterations.
    // Use smaller, asymmetric store blocks at FP8xFP4 prefill to save shared memory for sufficient TMA pipeline depth
    int store_block_m_l1 = block_m <= 16 ? 8 : block_m <= 96 ? 16 : block_m <= 128 ? 32 : block_m <= 192 ? 48 :
                           mma_kind == MmaKind::MXFP8FP4 ? 24 : 40;
    int store_block_m_l2 = (block_m == 240 and mma_kind == MmaKind::MXFP8FP4) ? 8 : store_block_m_l1;
    int block_k = 128 * 8 / get_element_bits(mma_kind);
    int cluster_size = 2, num_epilogue_warpgroups = 2;

    // Offline tuning hook: "cluster,block_m,store_block_m,block_k,epilogue_warpgroups" (5 ints, sets both L1 and L2)
    // or "cluster,block_m,store_block_m_l1,store_block_m_l2,block_k,epilogue_warpgroups" (6 ints);
    // `block_k` is in the pre-scaling 8-bit units above.
    if (const auto override_str = deep_jit::get_env<std::string>("DG_MEGA_MOE_TILES"); not override_str.empty()) {
        int v[6];
        const int n = std::sscanf(override_str.c_str(), "%d,%d,%d,%d,%d,%d",
                                  v + 0, v + 1, v + 2, v + 3, v + 4, v + 5);
        DG_HOST_ASSERT((n == 5 or n == 6) and "DG_MEGA_MOE_TILES needs 5 or 6 comma-separated ints");
        if (n == 5) {
            cluster_size = v[0], block_m = v[1], store_block_m_l1 = store_block_m_l2 = v[2];
            block_k = v[3] * 8 / get_element_bits(mma_kind), num_epilogue_warpgroups = v[4];
        } else {
            cluster_size = v[0], block_m = v[1], store_block_m_l1 = v[2], store_block_m_l2 = v[3];
            block_k = v[4] * 8 / get_element_bits(mma_kind), num_epilogue_warpgroups = v[5];
        }
    }

    // Check whether our `block_m` lies in `kCandidateBlockM`
    DG_HOST_ASSERT(std::any_of(
        layout::kCandidateBlockM, layout::kCandidateBlockM + layout::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; })
    );

    return {cluster_size, block_m, store_block_m_l1, store_block_m_l2, block_k, num_epilogue_warpgroups * 128};
}

static std::pair<int, int> get_pipeline_config_for_mega_moe(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& store_block_m_l1, const int& store_block_m_l2,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const MmaKind& mma_kind,
    const bool& use_packed_fp4_k64 = false, const bool& use_simt_pull = false,
    const int& num_pull_tokens = 1, int* capped_pull_tokens = nullptr,
    const int& min_stages = 2, const bool& is_gated = true,
    int* num_split_act_stages = nullptr) {
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumEpilogueStages = 2;
    constexpr int kNumTMAStoreStages = 2;
    const int elem_bits = get_element_bits(mma_kind);

    // Always multicast on A
    const int load_block_m = block_m / 2;

    // C/D output region: max of L1 output staging and L2 BF16 staging.
    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int l1_out_block_n = is_gated ? (block_n / 2) : block_n;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m_l1 * l1_out_block_n * kNumTMAStoreStages * elem_bits / 8;
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m_l2 * block_n * static_cast<int>(sizeof(nv_bfloat16));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    // Schedule task payloads
    constexpr int kNumScheduleStages = 2;
    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(sched::TaskInfo<true>));

    // Barriers (stage-independent): dispatch + tensor memory full/empty + combine (2 per epilogue warp)
    // + schedule task publish full/empty barriers.
    const int smem_barriers = (num_dispatch_warps + kNumEpilogueStages * 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;

    // Amax warp-pair reduction buffer for SwiGLU's cross-warp amax exchange.
    const int smem_amax_reduction = is_mma_with_sf(mma_kind) ?
        store_block_m_l1 * num_epilogue_warps * static_cast<int>(sizeof(float)) : 0;
    // Blockwise-128 merges the L2-activation amax across both CTAs of the cluster.
    const bool l2_amax_128 = mma_kind == MmaKind::MXFP8FP4 and gran_k == 128;
    const int smem_amax_exchange = l2_amax_128 ?
        align(num_epilogue_warpgroups * ((2 * (store_block_m_l1 / 8) * 4) * 16 + 2 * 8), kSmemAlignment) : 0;

    // Tensor memory pointer
    const int smem_tmem_ptr = 4;

    // One SF word packs 4 UE8M0 bytes, so a stage holds `ceil(block_k / (gran_k * 4))` words per row
    const int smem_sfa_per_stage = is_mma_with_sf(mma_kind) ?
        sf_block_m * ceil_div(block_k, gran_k * 4) * 4 : 0;
    const int smem_sfb_per_stage = is_mma_with_sf(mma_kind) ?
        sf_block_n * ceil_div(block_k, gran_k * 4) * 4 : 0;

    // Per-stage: A tile + B tile + optional SF tiles + full/empty barriers.
    // NOTES: for `MXFP8FP4` the FP4 weights are unpacked into 8-bit containers in smem,
    // so A and B always share the same per-element footprint, except with SM107's K=64 MMA, which reads them packed
    const int smem_a_size_per_stage = load_block_m * block_k * elem_bits / 8;
    const int smem_b_size_per_stage = block_n * block_k * (use_packed_fp4_k64 ? 4 : elem_bits) / 8;
    DG_HOST_ASSERT(smem_a_size_per_stage % kSmemAlignment == 0);
    DG_HOST_ASSERT(smem_b_size_per_stage % kSmemAlignment == 0);
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    // Non-dispatch fixed region
    const int smem_non_dispatch_fixed = smem_cd + smem_amax_reduction + smem_amax_exchange + smem_barriers +
        smem_task_info + smem_tmem_ptr;

    // Cap `num_pull_tokens` to the largest batch that still leaves at least `min_stages` pipeline stages
    int eff_pull_tokens = num_pull_tokens;
    if (not use_simt_pull and eff_pull_tokens > 1) {
        const int max_dispatch_bytes = smem_capacity - smem_non_dispatch_fixed - min_stages * smem_size_per_stage;
        const int max_send_bytes = (std::max(0, max_dispatch_bytes) / kSmemAlignment) * kSmemAlignment;
        const int per_token_send_bytes = static_cast<int>(
            layout::Buffer(layout::Data(num_bytes_per_pull), num_dispatch_warps, 1).get_num_bytes());
        eff_pull_tokens = std::clamp(eff_pull_tokens, 1, std::max(1, max_send_bytes / per_token_send_bytes));
    }
    if (capped_pull_tokens != nullptr)
        *capped_pull_tokens = eff_pull_tokens;

    // Dispatch region (`expert_token_count` and `dispatch_send_buffer` have disjoint lifetimes and share a union)
    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    // NOTES: the SIMT pull goes through registers, and the kernel keeps 16 bytes per warp
    const int smem_send_buffers_size = align(use_simt_pull ? 16 * num_dispatch_warps :
        static_cast<int>(layout::Buffer(layout::Data(num_bytes_per_pull), num_dispatch_warps, eff_pull_tokens).get_num_bytes()),
        kSmemAlignment);
    const int smem_dispatch_size = std::max(smem_expert_count_size, smem_send_buffers_size);

    // Fixed total
    const int smem_fixed = smem_dispatch_size + smem_non_dispatch_fixed;

    // Select maximum number of stages
    const int num_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(num_stages >= 2);

    // Split rings: the activations come from L2 and need fewer stages in flight than the weights read from HBM.
    // `*num_split_act_stages` requests the activation ring depth and is cleared unless the weights gain a stage
    if (num_split_act_stages != nullptr and *num_split_act_stages > 0) {
        const int smem_size_per_act_stage = smem_a_size_per_stage + smem_sfa_per_stage + smem_stage_barriers;
        const int smem_size_per_weight_stage = smem_b_size_per_stage + smem_sfb_per_stage + smem_stage_barriers;
        const int smem_acts = smem_fixed + *num_split_act_stages * smem_size_per_act_stage;
        const int num_weight_stages = (smem_capacity - smem_acts) / smem_size_per_weight_stage;
        if (*num_split_act_stages <= num_stages and num_weight_stages > num_stages)
            return {num_weight_stages, smem_acts + num_weight_stages * smem_size_per_weight_stage};
        *num_split_act_stages = 0;
    }

    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

static MegaMoEConfig get_mega_moe_config(const MegaMoEConfigParams& cfg) {
    const auto& [num_ranks, num_experts, num_experts_per_rank,
                 num_max_tokens_per_rank, num_tokens, num_topk,
                 hidden, intermediate_hidden,
                 num_ring_tokens, num_sf_ring_tokens,
                 mma_kind, global_num_tokens,
                 fp4_weights, gran_k, has_shared, num_shared_experts, is_gated,
                 use_fp8_combine, with_post_expert_norm,
                 allow_in_kernel_combine, native_weight_layout] = cfg;

    // Block config: SM103 240-row and SM107 256-row NVFP4 tiles only with intermediates of 4096 or more (narrower ones
    // measured flat or slower on SM107), and without shared experts
    const bool allow_large_block_m = intermediate_hidden >= 4096 and not has_shared;
    const bool allow_small_decode_block_m = not has_shared;
    const bool allow_wide_decode_block_m =
        has_shared and allow_wide_decode_block_m_for_mega_moe(
            num_ranks, num_experts, mma_kind, fp4_weights, use_fp8_combine);
    auto [cluster_size, block_m, store_block_m_l1, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens,
                                      mma_kind, global_num_tokens, allow_large_block_m, allow_small_decode_block_m,
                                      allow_wide_decode_block_m);
    DG_HOST_ASSERT(num_ring_tokens % block_m == 0);
    const int block_n = 128;
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = is_mma_with_sf(mma_kind) ?
        SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, mma_kind) : std::pair(0, 0);
    // NOTES: FP8 activations and FP4 weights (unpacked to 8-bit in smem) both use 128B swizzle;
    // NVFP4 keeps FP4 packed, so a 128B swizzle atom covers twice as many elements
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;

    // Thread layout
    const int num_dispatch_threads = 128;
    const int num_non_epilogue_threads = 128;

    // Pull: divide token bytes by 2 until <= num_max_pull_bytes
    const int num_max_pull_bytes = is_mma_with_sf(mma_kind) ? 8192 : 4096;
    const int num_token_bytes = hidden * get_element_bits(mma_kind) / 8;
    int num_bytes_per_pull = num_token_bytes;
    while (num_bytes_per_pull > num_max_pull_bytes) {
        DG_HOST_ASSERT(num_bytes_per_pull % 2 == 0);
        num_bytes_per_pull /= 2;
    }

    const auto sm10x_arch = get_sm10x_arch();
    const bool has_tile_override = not deep_jit::get_env<std::string>("DG_MEGA_MOE_TILES").empty();
    auto policy = get_mega_moe_arch_policy(sm10x_arch, cfg, {
        .block_m = block_m,
        .block_k = block_k,
        .store_block_m_l1 = store_block_m_l1,
        .store_block_m_l2 = store_block_m_l2,
        .num_token_bytes = num_token_bytes,
        .num_bytes_per_pull = num_bytes_per_pull,
        .has_tile_override = has_tile_override,
    });

    // The opt-in is collective. Even a prefill rank must be able to return
    // BF16 atomics to a small peer. Only the receiver applies the batch limit.
    const bool can_custom_combine =
        allow_in_kernel_combine and num_ranks > 1 and
        not has_shared and not use_fp8_combine and not with_post_expert_norm;
    const bool allow_atomic_peers =
        can_custom_combine and num_topk >= 2 and
        layout::has_combine_space(num_ring_tokens, 2 * layout::kMaxAtomicCombineTokens, hidden) and
        deep_jit::get_env<int>("DG_MEGA_MOE_IN_KERNEL_COMBINE", 0) != 0;
    const bool use_in_kernel_combine = allow_atomic_peers and num_tokens <= layout::kMaxAtomicCombineTokens;

    const int max_sentinel_tokens = layout::can_use_extended_sentinel(num_ranks, num_topk)
        ? layout::kMaxExtendedDispatchTokens : layout::kMaxFastDispatchTokens;
    const bool sentinel_decode =
        can_custom_combine and not allow_atomic_peers and num_tokens <= max_sentinel_tokens and
        layout::can_use_sentinel_combine(num_ranks, num_topk, hidden, num_ring_tokens);

    // Load two packed weight slices per stage for wide decode and dense tiles.
    // Keep the original 64-element MMA order and one scale word per 128 elements.
    const bool wide_decode = sentinel_decode and num_topk <= 8 and hidden >= 7168;
    if (policy.mainloop == MegaMoEMainloop::SM107PackedK64 and policy.use_simt_pull and
        not has_tile_override and native_weight_layout and not has_shared and
        num_ranks > 16 and num_ranks <= layout::kMaxSentinelRanks and
        (wide_decode or block_m == 96 or block_m == 128) and hidden % 256 == 0 and intermediate_hidden % 256 == 0)
        block_k = 256;

    // Use one warpgroup for the two stores of a small tile. Larger batches
    // keep both warpgroups for combine, with shorter stores on 32-row tiles.
    if (sentinel_decode and not has_tile_override and block_m <= 32) {
        if (num_tokens <= 16)
            num_epilogue_threads = 128;
        else if (block_m == 32)
            policy.store_block_m_l1 = policy.store_block_m_l2 = 8;
    }

    // Opt-in: whole tokens of one pull chunk batch into one TMA transaction (not the SIMT pull, nor the one-shot full-pool pull).
    // A batch must not wait on its own unpublished tokens, so require the ring to cover the full pool.
    const bool ring_covers_full_pool =
        num_ring_tokens >= layout::get_num_max_pool_tokens(num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const bool is_full_pool_pull = not has_shared and num_token_bytes == num_bytes_per_pull and intermediate_hidden / block_k <= 32 and
        ring_covers_full_pool;
    int num_pull_tokens = 1;
    if (mma_kind != MmaKind::BF16 and not policy.use_simt_pull and not is_full_pool_pull and ring_covers_full_pool and
            num_token_bytes == num_bytes_per_pull) {
        num_pull_tokens = std::clamp(deep_jit::get_env<int>("DG_MEGA_MOE_PULL_TOKENS", 1), 1, 32);
    }

    // L1 lead (>= 192 rows per expert on average): no L1 warmup, L1 claims stay one L2 wave ahead. Needs a full-pool ring;
    // gated by measured perf (off for hidden > 6144 and on SM100), `DG_MEGA_MOE_L1_LEAD=0/1` overrides
    const int64_t num_total_tokens = global_num_tokens.value_or(static_cast<int64_t>(num_tokens) * num_ranks);
    const int l1_lead_env = deep_jit::get_env<int>("DG_MEGA_MOE_L1_LEAD", -1);
    const bool use_l1_lead = mma_kind == MmaKind::NVFP4 and (l1_lead_env >= 0 ? l1_lead_env != 0 :
        sm10x_arch != SM10xArch::SM100 and ring_covers_full_pool and hidden <= 6144 and
        num_total_tokens * num_topk >= int64_t{192} * num_experts);

    // Pipeline
    const int min_stages = policy.mainloop == MegaMoEMainloop::SM103UltraK96 ? 3 : 2;
    // SM103 FP8 x FP4 128-row tiles with shared experts and SIMT pull: 8 activation stages leave room for a ninth weight stage
    int num_split_act_stages =
        sm10x_arch == SM10xArch::SM103 and mma_kind == MmaKind::MXFP8FP4 and fp4_weights and not use_fp8_combine and
        num_experts_per_rank <= 64 and policy.use_simt_pull and has_shared and not has_tile_override and
        block_m == 128 and policy.mainloop == MegaMoEMainloop::Default and policy.store_block_m_l1 == 16 ? 8 : 0;
    auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe(
        policy.smem_capacity,
        num_experts, hidden,
        block_m, block_n, block_k, num_bytes_per_pull,
        policy.store_block_m_l1, policy.store_block_m_l2,
        sf_block_m, sf_block_n, gran_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        mma_kind, uses_packed_fp4_weights(policy.mainloop), policy.use_simt_pull,
        num_pull_tokens, &num_pull_tokens, min_stages, is_gated, &num_split_act_stages);

    // Fall back to `Default` if the pipeline has too few stages for the selected mainloop (e.g. `DG_MEGA_MOE_TILES`
    // with large store tiles on SM103 K=96, which groups 3 stages at a time)
    if (not is_mega_moe_mainloop_valid(
            policy.mainloop, sm10x_arch, mma_kind, fp4_weights, block_m, block_k, gran_k, num_stages))
        policy.mainloop = MegaMoEMainloop::Default;
    store_block_m_l1 = policy.store_block_m_l1, store_block_m_l2 = policy.store_block_m_l2;
    DG_HOST_ASSERT(is_mega_moe_mainloop_valid(
        policy.mainloop, sm10x_arch, mma_kind, fp4_weights, block_m, block_k, gran_k, num_stages));

    // Async L1 -> L2 release: gated by measured perf, `DG_MEGA_MOE_L2_ASYNC_RELEASE=0/1` overrides
    const int async_l2_release_env = deep_jit::get_env<int>("DG_MEGA_MOE_L2_ASYNC_RELEASE", -1);
    const bool use_async_l2_release = async_l2_release_env >= 0 ? async_l2_release_env != 0 :
        sentinel_decode or hidden < 2 * intermediate_hidden or (hidden == 2 * intermediate_hidden and sm10x_arch != SM10xArch::SM107);

    // Sentinel combine next to shared experts (SM103 FP8 x FP4): their output takes one more sentinel row per token
    // across all four unused ring-signal tails (up to 256 tokens). Peers reply in the format a source advertises, so
    // `shared_sentinel` only depends on values that are equal on every rank.
    const uint32_t max_shared_sentinel_tokens =
        layout::get_max_shared_sentinel_tokens(num_ranks, num_topk, hidden, num_ring_tokens, 1);
    const bool shared_sentinel =
        has_shared and allow_in_kernel_combine and num_ranks > 1 and num_ranks <= 16 and
        mma_kind == MmaKind::MXFP8FP4 and fp4_weights and sm10x_arch == SM10xArch::SM103 and
        not use_fp8_combine and not with_post_expert_norm and
        max_shared_sentinel_tokens >= static_cast<uint32_t>(layout::kMaxFastDispatchTokens);
    const bool use_shared_sentinel = shared_sentinel and static_cast<uint32_t>(num_tokens) <= max_shared_sentinel_tokens;

    // Early pre-`cluster_sync` count publishing next to shared experts.
    // Capped at `256` tokens: above 256 tokens `SharedLinear1` already saturates HBM bandwidth at kernel entry.
    const int num_sms = get_num_sms_for_mega_moe();
    const bool early_dispatch_allowed =
        has_shared and num_ranks > 1 and mma_kind == MmaKind::MXFP8FP4 and fp4_weights and
        sm10x_arch == SM10xArch::SM103 and not use_fp8_combine and not with_post_expert_norm and num_sms > num_ranks;
    const int max_early_dispatch_tokens =
        shared_sentinel ? static_cast<int>(max_shared_sentinel_tokens) : layout::kMaxSharedSentinelTokens;
    const bool early_dispatch = early_dispatch_allowed and num_tokens <= max_early_dispatch_tokens;

    const bool use_fast_dispatch =
        sentinel_decode or early_dispatch or
        (num_ranks > 1 and num_tokens <= layout::kMaxFastDispatchTokens and not with_post_expert_norm);
    const auto dispatch_mode = not use_fast_dispatch ? MegaMoEDispatchMode::General :
        (num_tokens * num_topk <= num_dispatch_threads) ? MegaMoEDispatchMode::SingleRound :
                                                          MegaMoEDispatchMode::MultiRound;

    // Fence-free lossless 3-word-per-`uint4` sentinel sender-push for up to 48 tokens.
    // Strictly depends on rank-invariant shape and workspace parameters (never local `num_sms`), so every rank agrees
    // on the receive/cleanup protocol even if `set_num_sms` differs across ranks; each sender gates emission on `kNumSMs`.
    constexpr int kMaxPushTokensCap = 48;
    const int max_push_tokens = std::min(kMaxPushTokensCap, num_experts_per_rank);
    const int push_data_u4_per_lane = num_token_bytes / (16 * 32);
    const int push_sf_words = hidden / (gran_k * 4);
    const int push_raw_words_per_lane = push_data_u4_per_lane * 4 + math::ceil_div(push_sf_words, 32) + 1;
    const int push_encoded_u4_per_lane = math::ceil_div(push_raw_words_per_lane, 3);
    const int push_packet_u32 = push_encoded_u4_per_lane * 32 * 4;
    const bool sender_push =
        shared_sentinel and has_shared and num_ranks > 1 and num_ranks <= 16 and
        mma_kind == MmaKind::MXFP8FP4 and sm10x_arch == SM10xArch::SM103 and
        not with_post_expert_norm and
        max_push_tokens > 0 and num_token_bytes >= 512 and num_token_bytes <= 8192 and num_token_bytes % 512 == 0 and
        hidden % (gran_k * 4) == 0 and push_sf_words <= 64 and num_topk + 1 <= 32 and
        num_max_tokens_per_rank >= max_push_tokens * num_topk + push_packet_u32 and num_max_tokens_per_rank % 4 == 0;

    // Shared-expert L2 tasks after the routed tasks: borrows the idle cluster pairs during the final routed L1 -> L2
    // drain window on 16-row tiles and on 64-row tiles with non-blocking sentinel combine.
    const bool shared_l2_last =
        has_shared and mma_kind == MmaKind::MXFP8FP4 and fp4_weights and sm10x_arch == SM10xArch::SM103 and
        not use_fp8_combine and ((block_m <= 16 and num_tokens <= 16) or (use_shared_sentinel and block_m <= 64));

    const auto config = MegaMoEConfig {
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m_l1, store_block_m_l2,
        sf_block_m, sf_block_n, gran_k,
        num_ring_tokens, is_mma_with_sf(mma_kind) ? num_sf_ring_tokens : 0,
        swizzle_acts_mode, swizzle_weights_mode,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_bytes_per_pull, num_pull_tokens,
        policy.mainloop, policy.use_simt_pull, use_l1_lead,
        use_async_l2_release, dispatch_mode, allow_atomic_peers, use_in_kernel_combine,
        shared_l2_last, num_split_act_stages, shared_sentinel, use_shared_sentinel,
        early_dispatch, sender_push
    };

    // Print configs for the first time
    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS")) {
        const auto key = std::format(
            "MegaMoEConfig(num_ranks={}, num_experts={}, hidden={}, intermediate_hidden={}, num_max_tokens_per_rank={}, num_tokens={}, global_num_tokens={}, num_topk={}, mma_kind={}, fp4_weights={}, gran_k={}, is_gated={}, use_fp8_combine={}, has_shared={}, num_sms={}, allow_in_kernel_combine={}, with_post_expert_norm={}, shared_l2_last={}, block_m={}, num_split_act_stages={}, shared_sentinel={}, use_shared_sentinel={}, early_dispatch={}, sender_push={}, mainloop={}, use_simt_pull={})",
            num_ranks, num_experts, hidden, intermediate_hidden, num_max_tokens_per_rank, num_tokens,
            global_num_tokens.value_or(-1), num_topk, static_cast<int>(mma_kind), fp4_weights, gran_k,
            is_gated, use_fp8_combine, has_shared, get_num_sms_for_mega_moe(),
            allow_in_kernel_combine, with_post_expert_norm, config.shared_l2_last, config.block_m,
            config.num_split_act_stages, config.shared_sentinel, config.use_shared_sentinel, config.early_dispatch, config.sender_push,
            to_mainloop_name(config.mainloop), config.use_simt_pull);
        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << key << ": " << config << std::endl;
            printed.insert(key);
        }
    }
    return config;
}

} // namespace deep_gemm
