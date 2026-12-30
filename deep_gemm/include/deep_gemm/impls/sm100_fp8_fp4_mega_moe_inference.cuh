#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>
#include <deep_gemm/ptx/math.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

// SiTU (Kimi-K3 / EB): gate beta * tanh(g / beta) * sigmoid(g); up' linear_beta * tanh(u / linear_beta).
//
// The equal-transform shortcut is exact only for the K3 config: the gate identity
//     sigmoid(g) = (1 + tanh(g/2)) / 2,   tanh(g/2) = 2T / (1 + T^2),   T = tanh(g/4)
//   => 4 * tanh(g/4) * sigmoid(g) = 2T(1+T)^2 / (1 + T^2)
// needs beta == 4, and the tanh-only up branch needs linear_beta == 25. Both helpers fall back to
// the literal definition for any other pair, so a different config stays correct -- just slower.
template <bool kFastMath, float kSituBeta, float kSituLinearBeta>
__forceinline__ __device__ float2 sm100_fp8_fp4_mega_moe_situ_gate(float2 gate) {
    if constexpr (kSituBeta == 4.0f and kSituLinearBeta == 25.0f) {
        const float2 one = {1.0f, 1.0f};
        const float2 q = __fmul2_rn(gate, make_float2(0.25f, 0.25f));
        float2 t;
        if constexpr (kFastMath) {
            t = {__tanhf(q.x), __tanhf(q.y)};
        } else {
            t = {tanhf(q.x), tanhf(q.y)};
        }
        const float2 s = __fadd2_rn(t, one);                              // 1 + T
        const float2 d = __ffma2_rn(t, t, one);                           // 1 + T^2
        const float2 n = __fmul2_rn(__fadd2_rn(t, t), __fmul2_rn(s, s));  // 2T (1+T)^2
        if constexpr (kFastMath) {
            return __ffma2_rn(n, make_float2(math::fast_rcp(d.x), math::fast_rcp(d.y)), make_float2(0.0f, 0.0f));
        } else {
            return {n.x / d.x, n.y / d.y};
        }
    } else {
        float2 t;
        if constexpr (kFastMath) {
            t = {__tanhf(gate.x / kSituBeta), __tanhf(gate.y / kSituBeta)};
        } else {
            t = {tanhf(gate.x / kSituBeta), tanhf(gate.y / kSituBeta)};
        }
        const auto neg_gate_exp = make_float2(
            kFastMath ? __expf(-gate.x) : expf(-gate.x),
            kFastMath ? __expf(-gate.y) : expf(-gate.y));
        const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
        float2 sig;
        if constexpr (kFastMath) {
            sig = {math::fast_rcp(denom.x), math::fast_rcp(denom.y)};
        } else {
            sig = {1.0f / denom.x, 1.0f / denom.y};
        }
        return __fmul2_rn(__fmul2_rn(t, make_float2(kSituBeta, kSituBeta)), sig);
    }
}

template <bool kFastMath, float kSituBeta, float kSituLinearBeta>
__forceinline__ __device__ float2 sm100_fp8_fp4_mega_moe_situ_up(float2 up) {
    if constexpr (kSituBeta == 4.0f and kSituLinearBeta == 25.0f) {
        if constexpr (kFastMath) {
            const float2 q = __fmul2_rn(up, make_float2(0.04f, 0.04f));
            const float2 t = {__tanhf(q.x), __tanhf(q.y)};
            return __ffma2_rn(t, make_float2(kSituLinearBeta, kSituLinearBeta), make_float2(0.0f, 0.0f));
        } else {
            return {kSituLinearBeta * tanhf(up.x / kSituLinearBeta),
                    kSituLinearBeta * tanhf(up.y / kSituLinearBeta)};
        }
    } else {
        float2 t;
        if constexpr (kFastMath) {
            t = {__tanhf(up.x / kSituLinearBeta), __tanhf(up.y / kSituLinearBeta)};
        } else {
            t = {tanhf(up.x / kSituLinearBeta), tanhf(up.y / kSituLinearBeta)};
        }
        return __fmul2_rn(t, make_float2(kSituLinearBeta, kSituLinearBeta));
    }
}

// Barriers of the separate activation TMA ring; empty (no shared memory) when activations and weights share one ring
template <uint32_t kNumActStages>
struct ActRingBarriers {
    cutlass::arch::ClusterTransactionBarrier full[kNumActStages];
    cutlass::arch::ClusterTransactionBarrier empty[kNumActStages];
};
template <>
struct ActRingBarriers<0> {};

struct MegaMoEMainloopPlan {
    uint32_t max_tmem_cols;
    uint32_t k128_chunks_per_mma;
    uint32_t cols_per_ring_slot;
    uint32_t num_ring_slots;
    uint32_t num_base_sf_slots;
    uint32_t total_sf_cols;
    uint32_t alloc_tmem_cols;
    bool use_exclusive_tmem;
    bool run_base_loop;
};

template <
    MegaMoEMainloop kMainloop,
    MmaKind kMmaKind,
    uint32_t kNumAccumTmemCols,
    uint32_t kNumSFATmemCols,
    uint32_t kNumSFBTmemCols,
    uint32_t kNumStages,
    uint32_t kSwizzleAMode,
    uint32_t kSwizzleBMode
>
CUTLASS_HOST_DEVICE constexpr MegaMoEMainloopPlan make_mega_moe_mainloop_plan() {
    constexpr uint32_t kSFColsPerSlot = kNumSFATmemCols + kNumSFBTmemCols;
    constexpr bool kIsNVFP4 = (kMmaKind == MmaKind::NVFP4);
    // SM107 can allocate up to 576 columns with any mainloop
#if defined(__CUDA_ARCH__) and (__CUDA_ARCH__ == 1070)
    constexpr uint32_t kMaxTmemCols = 576u;
#else
    constexpr uint32_t kMaxTmemCols = 512u;
#endif
    constexpr uint32_t kFreeTmemCols = kMaxTmemCols - kNumAccumTmemCols;

    MegaMoEMainloopPlan plan {
        kMaxTmemCols,
        /*k128_chunks_per_mma=*/1u,
        /*cols_per_ring_slot=*/kSFColsPerSlot,
        /*num_ring_slots=*/1u,
        /*num_base_sf_slots=*/1u,
        /*total_sf_cols=*/kSFColsPerSlot,
        /*alloc_tmem_cols=*/0u,
        /*use_exclusive_tmem=*/false,
        /*run_base_loop=*/true,
    };

    if constexpr (kMainloop == MegaMoEMainloop::SM103UltraK96) {
        DG_STATIC_ASSERT(kNumStages >= 3u and kSwizzleAMode == 128u and kSwizzleBMode == 128u,
                         "SM103 K=96 needs 128B swizzles and at least 3 stages");
        constexpr uint32_t kK96ColsPerSlot = 3u * kSFColsPerSlot;
        constexpr uint32_t kMaxK96Slots = kFreeTmemCols / kK96ColsPerSlot;
        DG_STATIC_ASSERT(kMaxK96Slots >= 2u, "SM103 K=96 needs 2 TMEM SF slots (BLOCK_M <= 192)");
        constexpr uint32_t kNumSlots = kMaxK96Slots < 4u ? kMaxK96Slots : 4u;
        plan.cols_per_ring_slot = kK96ColsPerSlot;
        plan.num_ring_slots = kNumSlots;
        plan.num_base_sf_slots = kNumSlots * 3u;
        plan.total_sf_cols = kNumSlots * kK96ColsPerSlot;
    } else if constexpr (kMainloop == MegaMoEMainloop::SM107K128) {
        DG_STATIC_ASSERT(kSwizzleAMode == 128u and kSwizzleBMode == 128u, "SM107 K=128 needs 128B swizzles");
        constexpr uint32_t kChunksPerMMA = kIsNVFP4 ? 2u : 1u;
        constexpr uint32_t kK128ColsPerSlot = kChunksPerMMA * kSFColsPerSlot;
        constexpr uint32_t kMaxK128Slots = kFreeTmemCols / kK128ColsPerSlot;
        DG_STATIC_ASSERT(kMaxK128Slots >= 1u, "SM107 K=128 needs a TMEM SF slot");
        constexpr uint32_t kNumSlots = kMaxK128Slots < 4u ? kMaxK128Slots : 4u;
        plan.k128_chunks_per_mma = kChunksPerMMA;
        plan.cols_per_ring_slot = kK128ColsPerSlot;
        plan.num_ring_slots = kNumSlots;
        plan.total_sf_cols = kNumSlots * kK128ColsPerSlot;
        plan.run_base_loop = false;
    }

    const uint32_t raw_tmem_cols = kNumAccumTmemCols + plan.total_sf_cols;
    // Above 512 columns only SM107's exclusive allocation exists (any multiple of 32 up to 576).
    // Safe here: MegaMoE at BM >= 240 runs 1 CTA/SM with a single TMEM allocation; BM <= 192 stays <= 512.
    plan.use_exclusive_tmem = (raw_tmem_cols > 512u);
    plan.alloc_tmem_cols = plan.use_exclusive_tmem
        ? math::constexpr_align<uint32_t>(raw_tmem_cols, 32u)
        : (raw_tmem_cols <=  32u ?  32u :
           raw_tmem_cols <=  64u ?  64u :
           raw_tmem_cols <= 128u ? 128u :
           raw_tmem_cols <= 256u ? 256u : 512u);
    return plan;
}

enum class MegaMoECombineMode {
    Normal   = 0,  // Traditional cross-rank ready signal + TMA/global combine
    Sentinel = 1,  // Decode ranks poll BF16 sentinel-XORed words in unused ring signal tails
    Atomic   = 2,  // Opt-in in-kernel v4.bf16x2 atomic accumulation (`DG_MEGA_MOE_IN_KERNEL_COMBINE=1`)
};

enum class MegaMoEPullMode {
    Shared          = 0,  // Shared row loop across all pull warps (prefix-scan or round-robin)
    PerExpert       = 1,  // Dedicated groups per expert; wait all source counts then prefix scan
    DirectPerExpert = 2,  // Dedicated warp per (expert, source); direct first row then overflow scan
    DirectLeading   = 3,  // Reserve groups for first tile of leading experts, then rejoin shared loop
};

enum class MegaMoEFC1Prefetch {
    None         = 0,
    TailAndHead  = 1,  // Weight warp warms tail 12 slices; partner scheduler warp warms head 12 slices
    PairedSlices = 2,  // 32-row tile: tail 10 + middle slices 2..9 & 10..17
    TailAndAhead = 3,  // 64/96-row tile: tail + head + activation-wait lookahead
};

// Locate (rank, index_in_rank) for a row in rank-major prefix order across a 32-lane warp.
__forceinline__ __device__ void select_rank_prefix_scan(
    uint32_t rank_end, uint32_t rank_count, uint32_t row,
    uint32_t& out_rank, uint32_t& out_in_rank) {
    out_rank = __popc(__ballot_sync(0xffffffff, rank_end <= row));
    out_in_rank = row - ptx::exchange(rank_end - rank_count, out_rank);
}

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M_L1, uint32_t STORE_BLOCK_M_L2,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    MmaKind kMmaKind,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    MegaMoEActivation kActivation,
    bool kFastMath,
    bool kUseXScales,
    bool kWithL1Alphas,
    bool kWithL2Alphas,
    bool kWithL2ActScales,
    // When true, the L2 epilogue ships FP8 E4M3 + a per-(token, N block) UE8M0 SF over
    // NVLink instead of BF16, and the combine reduce dequantizes on the fly. Halves the
    // second all-to-all's bytes per token. Independent of the MMA kind, which only
    // controls the dispatch a2a and the mainloops.
    bool kUseFp8Combine,
    typename weight_dtype_t,
    float kSituBeta = 4.0f,
    float kSituLinearBeta = 25.0f,
    bool kWithPostExpertNorm = false,
    bool kPostNormWeightFirst = false,
    bool kPostNormHasWeight = false,
    float kPostNormEps = 0.0f,
    MegaMoEWeightLayout kWeightLayout = MegaMoEWeightLayout::GateUpBlock8,
    // MMA mainloop (Default / SM107PackedK64 / SM103UltraK96 / SM107K128)
    MegaMoEMainloop kMainloop = MegaMoEMainloop::Default,
    // SIMT dispatch pull (no SMEM send buffer)
    bool kUseSimtPull = false,
    // Claim L1 tasks one L2 wave ahead of the L2 tasks, in linear expert order (no LPT swizzle)
    bool kUseL1Lead = false,
    uint32_t kGranK = get_sf_gran_k(kMmaKind),
    bool kBroadcastY = false,
    uint32_t kNumPullTokens = 1,
    // RMSNorm of the combined output (over the BF16-rounded output when `y` is BF16 or MXFP8 without residual),
    // optional residual / extra-residual add + residual_out write, and FP32 or MXFP8 `y` (rounded to BF16 before FP8 quant)
    bool kWithRMSNorm = false,
    bool kIsOutputFP32 = false,
    bool kPostNormPerExpertWeight = false,
    bool kWithResidual = false,
    bool kWithExtraResidual = false,
    bool kWriteResidualOut = false,
    bool kIsOutputMXFP8 = false,
    // Non-blocking L1 -> L2 readiness release (`get_mega_moe_config`)
    bool kUseAsyncL2Release = false,
    // Small-B tail-SM dispatch mode
    MegaMoEDispatchMode kDispatchMode = MegaMoEDispatchMode::General,
    // Support atomic replies independently of this rank's receive protocol.
    bool kAllowAtomicPeers = false,
    bool kUseInKernelCombine = false,
    // Shared-expert L2 tasks after the routed tasks (`get_mega_moe_config`)
    bool kSharedL2Last = false,
    // Activation stages when the activations cycle through their own TMA ring (0 = one ring shared with the weights)
    uint32_t kNumSplitActStages = 0,
    // Sentinel combine next to shared experts: their output takes one more sentinel row per token
    bool kSharedSentinel = false,
    // This launch combines by sentinel rows next to shared experts, whatever its dispatch mode
    bool kUseSharedSentinel = false,
    // Publish decode routes before the 2-CTA cluster sync next to shared experts (`get_mega_moe_config`)
    bool kEarlyDispatchFlag = false,
    // Fence-free lossless sentinel sender-push capability (`get_mega_moe_config`)
    bool kSenderPush = false,
    // 2-parity workspace metadata eliminates the trailing cross-rank nvlink_barrier
    bool kDropTrailingBarrier = (kNumRanks > 1) and (not kBroadcastY),
    bool kHasShared = (kNumSharedExperts > 0),
    bool kIsGated = is_gated_activation(kActivation),
    uint32_t L1_SHAPE_N = kIsGated ? kIntermediateHidden * 2 : kIntermediateHidden,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = sched::TaskInfo<kHasShared>
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp8_fp4_mega_moe_impl(void* y,
                            int* cumulative_local_expert_recv_stats,
                            const float* __restrict__ l1_alphas,
                            const float* __restrict__ l2_alphas,
                            const float* __restrict__ l2_act_scales,
                            const float* __restrict__ post_expert_norm_weight,
                            const uint32_t num_tokens,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
                            const uint8_t* sm_locality_domains,
                            const __grid_constant__ layout::MegaMoEPartialActMaps partial_act_maps,
                            const __grid_constant__ layout::MegaMoECombineEpilogueArgs combine_epilogue) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    constexpr bool kSplitRings = kNumSplitActStages != 0;
    constexpr uint32_t kNumActStages = kSplitRings ? kNumSplitActStages : kNumStages;
    DG_STATIC_ASSERT(not kSplitRings or kMainloop == MegaMoEMainloop::Default, "Split rings need the default mainloop");
    constexpr bool kUseShuffledWeights = kWeightLayout == MegaMoEWeightLayout::RowShuffled;
    constexpr bool kUseUpGateBlock16 = kWeightLayout == MegaMoEWeightLayout::UpGateBlock16;
    constexpr bool kUseInterleavedWeights = kWeightLayout == MegaMoEWeightLayout::GateUpInterleaved or kUseUpGateBlock16;
    constexpr bool kUseConcatWeights = kWeightLayout == MegaMoEWeightLayout::GateUpConcat;
    constexpr bool kUseSitu = kActivation == MegaMoEActivation::SiTU;
    constexpr bool kUsePowLU = kActivation == MegaMoEActivation::PowLU3p5;
    constexpr bool kUseReLU2 = kActivation == MegaMoEActivation::ReLU2;
    constexpr float kSwiGLUAlpha = kActivation == MegaMoEActivation::SwiGLUOAI ? 1.702f : 0.0f;
    constexpr uint32_t L1_OUT_BLOCK_N = kIsGated ? (BLOCK_N / 2) : BLOCK_N;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    // Use one domain when clusters cannot split evenly across device locality domains
    constexpr uint32_t kNumLocalityDomains =
        L1_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 and
        L2_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 ? kNumDeviceLocalityDomains : 1;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    DG_STATIC_ASSERT(not kWithPostExpertNorm or kNumSharedExperts == 0,
                     "Post-expert norm does not support shared experts");
    DG_STATIC_ASSERT(kWithPostExpertNorm or not kPostNormHasWeight,
                     "Post-expert norm weight without the post-expert norm");
    DG_STATIC_ASSERT(not kPostNormPerExpertWeight or
                     (kWithPostExpertNorm and kPostNormHasWeight and not kPostNormWeightFirst),
                     "Per-expert post-expert norm weight requires post-norm weight without weight-first");
    DG_STATIC_ASSERT(not kUseReLU2 or
                     (kMmaKind == MmaKind::MXFP8FP4 and kGranK == 32 and
                      kWeightLayout == MegaMoEWeightLayout::GateUpBlock8 and
                      not kHasShared and not kWithL1Alphas and not kUseXScales and
                      kActivationClamp == cute::numeric_limits<float>::infinity()),
                     "ReLU2 requires MXFP8FP4 (gran_k=32), gate_up_block8 weights, no shared experts, and no clamp");
    DG_STATIC_ASSERT(not kUseShuffledWeights or
                     (kNumSharedExperts == 0 and
                      (kMmaKind == MmaKind::NVFP4 or (kMmaKind == MmaKind::MXFP8FP4 and
                                                      cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>))),
                     "TRT weight layout requires routed NVFP4 or FP8xFP8 experts");
    DG_STATIC_ASSERT(not kUseConcatWeights or
                     (kMmaKind == MmaKind::MXFP8FP4 and kIsGated and
                      cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>),
                     "Gate/up concatenated weight layout requires gated FP8xFP8 experts");
    DG_STATIC_ASSERT(not kUseInterleavedWeights or
                     (kNumSharedExperts == 0 and
                      (kMmaKind == MmaKind::NVFP4 or (kMmaKind == MmaKind::MXFP8FP4 and
                                                      cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>))),
                     "Gate/up interleaved weight layout requires routed NVFP4 or FP8xFP8 experts");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    DG_STATIC_ASSERT(kMmaKind == MmaKind::NVFP4 or kMmaKind == MmaKind::MXFP4 or kMmaKind == MmaKind::MXFP8FP4,
                     "Invalid MMA kind");
    constexpr bool kIsNVFP4 = kMmaKind == MmaKind::NVFP4;
    constexpr bool kIsMXFP4 = kMmaKind == MmaKind::MXFP4;
    constexpr bool kIsFP4Acts = kIsNVFP4 or kIsMXFP4;

    // Workspaces and Buffer
    const auto buffer = layout::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        kMmaKind,
        kNumSharedExperts,
        kUseFp8Combine,
        kGranK
    );
    const auto workspace = buffer.workspace;

    // Compile-time policy for sentinel combine, tail-SM dispatch, and the low-latency path.
    // Derived solely from structural geometry and workspace invariants (no model-fingerprinted constants).
    constexpr bool kPackedFP4Weights = uses_packed_fp4_weights(kMainloop);
    constexpr uint32_t kNumAccumTmemCols = BLOCK_M * 2u;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32u;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32u;
    constexpr uint32_t kNumSFColsPerSlot = kNumSFATmemCols + kNumSFBTmemCols;
    constexpr auto kMainloopPlan = make_mega_moe_mainloop_plan<
        kMainloop, kMmaKind,
        kNumAccumTmemCols, kNumSFATmemCols, kNumSFBTmemCols,
        kNumStages, 128u, 128u>();
    constexpr uint32_t kNumTmemCols = kMainloopPlan.alloc_tmem_cols;
    constexpr uint32_t kNumHiddenTokenBytes = kHidden * (kIsFP4Acts ? 4u : 8u) / 8u;
    constexpr uint32_t kSFChunkK = kGranK * 4u;
    constexpr bool kEligibleForSentinel =
        (not kHasShared or kSharedSentinel) and not kUsePowLU and not kBroadcastY and
        not kWithPostExpertNorm and not kUseFp8Combine and not kIsOutputFP32 and
        not kIsOutputMXFP8 and not kWithResidual and not kWithRMSNorm and not kAllowAtomicPeers;
    // Sentinel rows per token: one per selection, plus one for the shared experts' output
    constexpr uint32_t kNumSentinelSlots = kNumTopk + (kHasShared ? 1u : 0u);
    constexpr uint32_t kCombineUint4PerSlot = kHidden / 8u;
    constexpr uint32_t kCombineUint4PerToken = kNumSentinelSlots * kCombineUint4PerSlot;
    constexpr uint32_t kMaxSharedSentinelTokens = layout::get_max_shared_sentinel_tokens(
        kNumRanks, kNumTopk, kHidden, kNumRingTokens, kHasShared ? 1u : 0u);
    constexpr bool kCanUseSentinel = kEligibleForSentinel and
        (kHasShared ? (kMaxSharedSentinelTokens >= static_cast<uint32_t>(layout::kMaxFastDispatchTokens)) :
                      layout::can_use_sentinel_combine(kNumRanks, kNumTopk, kHidden, kNumRingTokens));
    DG_STATIC_ASSERT(not (kHasShared and kCanUseSentinel and layout::can_use_extended_sentinel(kNumRanks, kNumTopk)),
                     "Inline routes are not supported next to shared experts");
    DG_STATIC_ASSERT(not kUseSharedSentinel or (kHasShared and kSharedSentinel), "Invalid shared sentinel launch");
    constexpr bool kMultiBankSharedSentinel = kCanUseSentinel and kHasShared and kSharedSentinel;
    DG_STATIC_ASSERT(not kMultiBankSharedSentinel or
                     (offsetof(layout::MegaMoESignals, l1_full_count) % 16 == 0 and
                      offsetof(layout::MegaMoESignals, l1_empty_count) % 16 == 0 and
                      offsetof(layout::MegaMoESignals, l2_full_mask) % 16 == 0 and
                      offsetof(layout::MegaMoESignals, l2_empty_count) % 16 == 0),
                     "Multi-bank sentinel combine requires 16-byte aligned signal arrays");
    constexpr uint32_t kBank0Tokens = layout::get_sentinel_bank0_tokens(kNumRingTokens, kNumSentinelSlots, kHidden);
    constexpr uint32_t kBank123Tokens = layout::get_sentinel_bank123_tokens(kNumRingTokens, kNumSentinelSlots, kHidden);
    // Rows of tokens past `kMaxFastDispatchTokens` on >16-rank decode live in the two L1 signal tails
    constexpr bool kExtendedSentinelRows = kCanUseSentinel and not kMultiBankSharedSentinel and
        layout::can_use_extended_sentinel(kNumRanks, kNumTopk);
    constexpr bool kInlineRoutes = kCanUseSentinel and layout::can_use_extended_sentinel(kNumRanks, kNumTopk);
    constexpr bool kUseSentinel = kCanUseSentinel and not kUseInKernelCombine and
        ((not kHasShared and kDispatchMode != MegaMoEDispatchMode::General) or kUseSharedSentinel);
    constexpr auto kCombineMode = kUseInKernelCombine ? MegaMoECombineMode::Atomic :
                                  kUseSentinel        ? MegaMoECombineMode::Sentinel :
                                                        MegaMoECombineMode::Normal;
    // Sender CTA partitioning and low-latency path gate.
    constexpr bool kSingleRound = (kDispatchMode == MegaMoEDispatchMode::SingleRound);
    constexpr bool kSplitSender = kUseSentinel and not kHasShared and kDropTrailingBarrier and
        kSingleRound and BLOCK_M <= 32u and kNumExperts % 2u == 0u and
        kNumExperts > 4u * kNumDispatchThreads and (kNumSMs - 2u) * kNumDispatchWarps >= kNumExperts;
    constexpr uint32_t kSendSMs = kSplitSender ? 2u :
        (kSingleRound or kNumExperts <= 2u * kNumDispatchThreads) ? 1u :
        (kNumRanks > 16u and kNumRanks % 4u == 0u and 4u * kNumExpertsPerRank <= kNumDispatchThreads) ? (kNumRanks / 4u) :
        kNumRanks;
    // Shared-expert launches keep the general SM layout and task loops
    constexpr bool kUseLowLatencyPath = kUseSentinel and not kHasShared and kDropTrailingBarrier and kNumSMs > kSendSMs + 1u;
    constexpr bool kEarlyDispatch = kEarlyDispatchFlag and kHasShared and not kUseLowLatencyPath and
        kDispatchMode != MegaMoEDispatchMode::General and kNumSMs > kNumRanks;
    // Counts with an inlined index exceed `kSentinelCountTag`, so only sentinel receivers may send them
    constexpr bool kInlineSingletons = kEarlyDispatch and kCombineMode == MegaMoECombineMode::Sentinel;
    constexpr uint32_t kNumPullSMs = kUseLowLatencyPath ? (kNumSMs - kSendSMs) : kNumSMs;
    // Pull warp layout and mode.
    constexpr bool kSplitPull = kUseLowLatencyPath or (kCanUseSentinel and kNumRanks > 16u and BLOCK_M == 128u);
    constexpr bool kCanDirectPerExpert = kUseLowLatencyPath and kUseSimtPull and kInlineRoutes and BLOCK_M <= 32u and
        kNumExpertsPerRank <= 32u and kNumHiddenTokenBytes >= 7168u and kNumPullSMs * kNumDispatchWarps >= kNumExperts;
    constexpr uint32_t kWarpsPerPull = (kUseSimtPull and kSplitPull and not kCanDirectPerExpert and
        kNumHiddenTokenBytes >= 7168u and kNumHiddenTokenBytes % 1024u == 0u and
        kHidden % (2u * kSFChunkK) == 0u and kNumDispatchWarps % 2u == 0u) ? 2u : 1u;
    constexpr bool kWidePull = kInlineRoutes and kWarpsPerPull == 2u;
    constexpr uint32_t kNumPullGroups = kNumPullSMs * kNumDispatchWarps / kWarpsPerPull;
    constexpr uint32_t kPullSpan = (kWidePull and BLOCK_M >= 64u and kNumDispatchWarps == 4u and kNumPullGroups % 8u == 0u) ? 8u : 1u;
    constexpr bool kCanPerExpert =
        (kUseLowLatencyPath or (kEarlyDispatch and kNumRanks <= static_cast<uint32_t>(layout::kMaxSentinelRanks))) and
        kSingleRound and kNumPullGroups >= kNumExpertsPerRank;
    constexpr uint32_t kCandLeadExperts = (BLOCK_M == 96u) ? 2u : 3u;
    constexpr uint32_t kCandLeadGroups = (BLOCK_M == 96u) ? 80u : 56u;
    constexpr uint32_t kLeadDirectRows = (BLOCK_M == 96u) ? 2u : 1u;
    constexpr bool kCanDirectLeading = kUseLowLatencyPath and kWidePull and not kCanDirectPerExpert and not kCanPerExpert and
        (BLOCK_M == 64u or BLOCK_M == 96u) and kNumExpertsPerRank >= kCandLeadExperts and
        kNumRanks * kLeadDirectRows <= BLOCK_M and kNumRanks * kLeadDirectRows <= kCandLeadGroups and
        kNumPullGroups >= 2u * kCandLeadExperts * kCandLeadGroups and kNumDispatchWarps == 4u;
    constexpr auto kPullMode = kCanDirectPerExpert ? MegaMoEPullMode::DirectPerExpert :
                               kCanPerExpert       ? MegaMoEPullMode::PerExpert :
                               kCanDirectLeading   ? MegaMoEPullMode::DirectLeading :
                                                     MegaMoEPullMode::Shared;
    DG_STATIC_ASSERT(kPullMode != MegaMoEPullMode::PerExpert or
                     kNumRanks <= static_cast<uint32_t>(layout::kMaxSentinelRanks),
                     "PerExpert pull assumes one lane per rank (kNumRanks <= 32)");
    constexpr uint32_t kLeadExperts = kCanDirectLeading ? kCandLeadExperts : 0u;
    constexpr uint32_t kGroups = (kPullMode == MegaMoEPullMode::DirectLeading) ? kCandLeadGroups :
                                 (kPullMode == MegaMoEPullMode::Shared) ? 1u : (kNumPullGroups / kNumExpertsPerRank);
    // FC1 prefetch on packed-weight low-latency tiles.
    constexpr bool kEnableFC1Prefetch = kUseLowLatencyPath and BLOCK_K == 256u and kPackedFP4Weights and
        not kUseShuffledWeights and not kUseInterleavedWeights and L1_SHAPE_K / BLOCK_K >= 24u;
    constexpr auto kFC1Prefetch = not kEnableFC1Prefetch ? MegaMoEFC1Prefetch::None :
        (BLOCK_M == 32u) ? MegaMoEFC1Prefetch::PairedSlices :
        (BLOCK_M == 64u or BLOCK_M == 96u) ? MegaMoEFC1Prefetch::TailAndAhead : MegaMoEFC1Prefetch::TailAndHead;

    // A decode rank can poll the returned BF16 words directly. Use the unused tails of the ring signals,
    // reserving enough space at the front for the smallest tile on any rank sharing this workspace.
    // The source advertises its choice in the high word of each count, including zero counts. Peers
    // can run different dispatch modes (e.g. 1 and 65 tokens) and still reply in the requested format.
    constexpr uint32_t kMaxRingBlocks = layout::MegaMoESignals::kNumMaxRingBlocks;
    constexpr uint32_t kCombineRows = layout::kMaxFastDispatchTokens * kNumSentinelSlots;
    constexpr uint64_t kCombineBlocks = layout::combine_mask_words(kCombineRows, kHidden);
    // On inline-routing launches, let TMA warps fetch descriptors on demand so dispatch starts immediately.
    if (warp_idx == 0 and not kInlineRoutes) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        if constexpr (kHasShared) {
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
        }
    }

    // Cluster ranks still use the physical block index.
    const uint32_t sm_idx = kUseLowLatencyPath ? kNumSMs - 1 - blockIdx.x : blockIdx.x;
    // Every dispatch mode publishes each expert sum once per rank. Count
    // those arrivals independently of the grid size chosen by each peer.
    constexpr uint64_t kRankArrival = 1ull << 32;
    constexpr uint64_t kNormalCountTag = 1ull << 32;
    constexpr uint64_t kSentinelCountTag = 2ull << 32;
    constexpr uint64_t kAtomicCountTag = 3ull << 32;
    constexpr uint64_t kCountTag =
        kCombineMode == MegaMoECombineMode::Atomic   ? kAtomicCountTag :
        kCombineMode == MegaMoECombineMode::Sentinel ? kSentinelCountTag :
                                                       kNormalCountTag;
    constexpr uint32_t kSentinelBit = kCanUseSentinel ? 1u << 31 : 0u;
    const auto combine_slots = reinterpret_cast<uint4*>(workspace.get_l2_full_mask_ptr(
        kCanUseSentinel ? (kMultiBankSharedSentinel ? kMaxRingBlocks - 2ull * kBank0Tokens * kCombineUint4PerToken :
                                                      kMaxRingBlocks - kCombineBlocks) : 0));
    const auto combine_slot = [&](uint32_t token, uint32_t slot) {
        // The destination's batch can differ from ours. Use the same mapping
        // on every sender, including general-path senders. Each L1 array has
        // half the bytes of the L2 array at the same ring block offset.
        if constexpr (kMultiBankSharedSentinel) {
            uint4* tok_base = combine_slots + token * kCombineUint4PerToken;
            if (token >= kBank0Tokens + 2u * kBank123Tokens)
                tok_base = reinterpret_cast<uint4*>(workspace.get_l2_empty_count_ptr(kMaxRingBlocks)) -
                    (kBank123Tokens - (token - (kBank0Tokens + 2u * kBank123Tokens))) * kCombineUint4PerToken;
            else if (token >= kBank0Tokens + kBank123Tokens)
                tok_base = reinterpret_cast<uint4*>(workspace.get_l1_empty_count_ptr(kMaxRingBlocks)) -
                    (kBank123Tokens - (token - (kBank0Tokens + kBank123Tokens))) * kCombineUint4PerToken;
            else if (token >= kBank0Tokens)
                tok_base = reinterpret_cast<uint4*>(workspace.get_l1_full_count_ptr(kMaxRingBlocks)) -
                    (kBank123Tokens - (token - kBank0Tokens)) * kCombineUint4PerToken;
            return tok_base + slot * kCombineUint4PerSlot;
        }
        if constexpr (kExtendedSentinelRows) {
            constexpr auto rows = layout::kMaxFastDispatchTokens / 2;
            constexpr auto start = kMaxRingBlocks - kCombineBlocks;
            if (token >= layout::kMaxFastDispatchTokens) {
                const auto ptr = token < layout::kMaxFastDispatchTokens + rows ?
                    workspace.get_l1_full_count_ptr(start) : workspace.get_l1_empty_count_ptr(start);
                return reinterpret_cast<uint4*>(ptr) + (token % rows * kNumSentinelSlots + slot) * (kHidden / 8);
            }
        }
        return combine_slots + (token * kNumSentinelSlots + slot) * (kHidden / 8);
    };

    // Fence-free lossless 3-word-per-`uint4` sentinel sender-push for up to 48 tokens:
    // pack 3 raw 32-bit words per `uint4` with bit 31 = 1 in every lane so zero means pending.
    constexpr uint64_t kPushRankBit = 1ull << 62;
    constexpr uint32_t kMaxPushTokens = math::constexpr_min(48u, kNumExpertsPerRank);
    constexpr uint32_t kMode1MaxPushTokens = math::constexpr_min(kMaxPushTokens, kNumDispatchThreads / kNumTopk);
    constexpr uint32_t kPushDataUint4PerLane = kNumHiddenTokenBytes / (16u * 32u);
    constexpr uint32_t kPushSFUint32 = kHidden / kSFChunkK;
    constexpr uint32_t kPushSFWordsPerLane = math::constexpr_ceil_div(kPushSFUint32, 32u);
    constexpr uint32_t kPushRawWordsPerLane = kPushDataUint4PerLane * 4u + kPushSFWordsPerLane + 1u;
    constexpr uint32_t kPushEncodedUint4PerLane = math::constexpr_ceil_div(kPushRawWordsPerLane, 3u);
    constexpr uint32_t kPushPaddedWordsPerLane = kPushEncodedUint4PerLane * 3u;
    constexpr uint32_t kPushPacketUint32 = kPushEncodedUint4PerLane * 32u * 4u;
    constexpr uint32_t kNumPushPairs = kMaxPushTokens * kNumRanks;
    DG_STATIC_ASSERT(kNumPushPairs <= kNumExperts, "Push pairs must fit within per-expert cleanup pairs");
    constexpr uint32_t kNumPushCTAs = math::constexpr_ceil_div(kNumPushPairs, kNumDispatchWarps);
    constexpr uint32_t kSharedL1WaveSMs =
        math::constexpr_align(math::constexpr_ceil_div(L1_SHAPE_N * kNumSharedExperts, BLOCK_N), 2u);
    constexpr uint32_t kMinSenderPushSMs =
        math::constexpr_align(kNumRanks, 2u) + math::constexpr_align(kNumPushCTAs, 2u) + kSharedL1WaveSMs;
    constexpr bool kCanPushTokens =
        kSenderPush and kHasShared and kSharedSentinel and kDropTrailingBarrier and not kUseLowLatencyPath and
        not kBroadcastY and not kWithPostExpertNorm and not kUsePowLU and kWarpsPerPull == 1u and
        (kMaxPushTokens > 0u) and (kNumHiddenTokenBytes >= 512u) and (kNumHiddenTokenBytes <= 8192u) and
        (kNumHiddenTokenBytes % 512u == 0u) and (kHidden % kSFChunkK == 0u) and
        (kPushSFUint32 <= 64u) and (kNumTopk + 1u <= 32u) and (kNumRanks <= 16u) and
        (kNumMaxTokensPerRank >= kMaxPushTokens * kNumTopk + kPushPacketUint32) and (kNumMaxTokensPerRank % 4u == 0u);
    constexpr bool kCanPushThisMode =
        kCanPushTokens and kEarlyDispatch and kCombineMode == MegaMoECombineMode::Sentinel and
        (kNumSMs >= kMinSenderPushSMs);
    constexpr bool kAlwaysPushSingleRound =
        kCanPushThisMode and kSingleRound and (kMaxPushTokens * kNumTopk >= kNumDispatchThreads);
    constexpr uint32_t kModeMaxPushTokens = kSingleRound ? kMode1MaxPushTokens : kMaxPushTokens;
    constexpr uint32_t kModePushPairs = kModeMaxPushTokens * kNumRanks;
    constexpr uint32_t kModePushCTAs = math::constexpr_ceil_div(kModePushPairs, kNumDispatchWarps);
    constexpr uint32_t kModeSenderClusterSMs = math::constexpr_align(kSingleRound ? 1u : kNumRanks, 2u);
    constexpr uint32_t kPushWordBase = kCanPushTokens ? (kNumMaxTokensPerRank - kPushPacketUint32) : 0u;
    constexpr uint32_t kFirstPushSM = kCanPushThisMode ?
        (kNumSMs - kModeSenderClusterSMs - math::constexpr_align(kModePushCTAs, 2u)) : 0u;

    // Ordinary top-k slots retain partials after prefill. Keep both atomic
    // parities in the zero-initialized mask tail instead. Each receiver clears
    // its live rows after consuming them, before publishing the next dispatch.
    constexpr uint32_t kAtomicRows = 2 * layout::kMaxAtomicCombineTokens;
    DG_STATIC_ASSERT(kCombineMode != MegaMoECombineMode::Atomic or kAllowAtomicPeers, "Atomic receiver needs atomic peer support");
    DG_STATIC_ASSERT(not kAllowAtomicPeers or layout::has_combine_space(kNumRingTokens, kAtomicRows, kHidden),
                     "Atomic combine overlaps the ring");
    const auto atomic_buffer = [&]() {
        constexpr auto words = layout::combine_mask_words(kAtomicRows, kHidden);
        const auto base = workspace.get_l2_full_mask_ptr(kAllowAtomicPeers ? kMaxRingBlocks - words : 0);
        return reinterpret_cast<uint4*>(base) + workspace.dispatch_parity * layout::kMaxAtomicCombineTokens * (kHidden / 8);
    };

    // Dispatch acquired this source's count before making the row available.
    // Cleanup cannot reset it until every FC2 epilogue has finished.
    const auto wants_atomic_reply = [&](uint32_t peer, uint32_t expert) {
        if constexpr (kAllowAtomicPeers) {
            const auto count = ptx::ld_volatile(workspace.get_expert_recv_count_ptr(peer, expert));
            return (count >> 32) == (kAtomicCountTag >> 32);
        }
        return false;
    };

    // XOR a pair of signaling NaNs into each 32-bit word so zero means pending. Quiet that
    // exceptional pair explicitly: FP32 accumulation would quiet it anyway. Every transmitted
    // word is then nonzero, even when a whole expert output is zero or NaN.
    constexpr uint32_t kSentinelXor = 0x7f817f81u;
    const auto encode_pair = [](uint32_t word) {
        return (word == kSentinelXor ? 0x7fff7fffu : word) ^ kSentinelXor;
    };

    constexpr uint32_t kNumElemBits = kIsFP4Acts ? 4 : 8;
    constexpr uint32_t kNumMaxPoolTokens = layout::get_num_max_pool_tokens<uint32_t>(
        kNumRanks, kNumMaxTokensPerRank, kNumTopk, kNumExpertsPerRank);
    constexpr bool kRingCoversFullPool = kNumRingTokens >= kNumMaxPoolTokens;
    constexpr bool kUseFullPoolFP8FP4Path =
        not kHasShared and kRingCoversFullPool and kNumHiddenTokenBytes == kNumBytesPerPull and
        (L2_SHAPE_K / BLOCK_K) <= 32;
    // The TMA pull batches whole tokens, one per lane, into a single transaction
    constexpr bool kBatchedPull = kNumPullTokens > 1 and not kUseSimtPull and not kUseFullPoolFP8FP4Path;
    DG_STATIC_ASSERT(kNumPullTokens <= 32 and (not kBatchedPull or (kNumHiddenTokenBytes == kNumBytesPerPull and kRingCoversFullPool)),
                     "A pull batch holds whole tokens and requires the ring to cover the full pool");
    const auto get_ring_block_idx = [](const uint32_t& pool_block_idx) {
        if constexpr (kRingCoversFullPool)
            return pool_block_idx;
        else
            return pool_block_idx % kNumRingBlocks;
    };
    const auto get_ring_token_idx = [](const uint32_t& pool_token_idx) {
        if constexpr (kRingCoversFullPool)
            return pool_token_idx;
        else
            return pool_token_idx % kNumRingTokens;
    };
    const auto get_ring_wave_idx = [](const uint32_t& pool_block_idx) {
        if constexpr (kRingCoversFullPool)
            return 0u;
        else
            return pool_block_idx / kNumRingBlocks;
    };

    using L2KBlockDependency = sched::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, L1_OUT_BLOCK_N>;

    // SF and its buffer configs
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    // SF words held by one stage, and how many K blocks one TMA load feeds.
    constexpr uint32_t kNumSFWordsPerStage = math::constexpr_ceil_div(BLOCK_K, kSFChunkK);
    constexpr uint32_t kNumSFStagesPerLoad = math::constexpr_ceil_div(kSFChunkK, BLOCK_K);
    // Blockwise-128 quantizes the L2 GEMM's activations over a whole 128-element group spanning
    // both CTAs, so the L1 epilogue merges the cluster amax before casting and stores one byte per group
    constexpr bool kL2AmaxPer128 = kMmaKind == MmaKind::MXFP8FP4 and kGranK == 128;
    DG_STATIC_ASSERT(not kL2AmaxPer128 or BLOCK_K == 128,
                     "The per-128 amax group is the epilogue's 128-wide K span");
    // One SF word per operand per K block, and the same word reused across a blockwise-128 group
    DG_STATIC_ASSERT(kSFChunkK % BLOCK_K == 0 or BLOCK_K % kSFChunkK == 0,
                     "An SF word must evenly divide, or be divided by, BLOCK_K");
    DG_STATIC_ASSERT(kGranK == get_sf_gran_k(kMmaKind) or BLOCK_K == 128,
                     "Blockwise-128 SFs need 128-wide K blocks (one SF word per four blocks)");
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // UTCCP 4x32 transpose index mapping within each 128-element group
    const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_expert) {
        const uint32_t idx = token_idx_in_expert % BLOCK_M;
        return token_idx_in_expert / BLOCK_M * SF_BLOCK_M +
               (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    constexpr uint32_t kCombineGranK = 128;
    DG_STATIC_ASSERT(kHidden % kCombineGranK == 0, "kHidden must be a multiple of 128 for FP8 combine SF");
    // Data types
    // NOTES: MXFP8FP4 uses FP8 (e4m3) activations with FP4 (e2m1) weights unpacked into
    // 8-bit smem containers; NVFP4/MXFP4 use packed FP4 for both. A and B tiles are therefore
    // always addressed in bytes, and only the MMA instruction descriptor sees the real formats.
    // Dense `float_e2m1_t` resolves to `MXF4Format::E2M1`, `float_e2m1_unpacksmem_t` to
    // `MXF8F6F4Format::E2M1` — mixing them up launches but hits `cudaErrorIllegalInstruction`
    using a_dtype_t = uint8_t;
    using b_dtype_t = uint8_t;
    using shared_b_dtype_t = uint8_t;
    using mma_a_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;
    using mma_b_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, weight_dtype_t>;
    constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
    using mma_shared_b_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;
    using sf_fmt_t = cute::conditional_t<kIsNVFP4, cutlass::float_ue4m3_t, cutlass::float_ue8m0_t>;

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t BLOCK_K_BYTES = BLOCK_K * kNumElemBits / 8;
    constexpr uint32_t UMMA_BLOCK_K_BYTES = 128;
    constexpr uint32_t UMMA_K_BYTES = 32;
    // SM107's K=64 `kind::mxf8f6f4` UMMA consumes two consecutive per-32 SFs and reads E2M1 operands packed
    // (2 per byte), so the routed FP4 weights are loaded packed (`16U4_ALIGN8B`) and a weight
    // stage holds half the bytes. The FP8 shared expert then splits each 128-wide K block into two 64-wide
    // halves of the same 64-byte rows: its SF words still cover 128-wide K, and each half picks its two SFs by ID
    constexpr uint32_t UMMA_K = kPackedFP4Weights ? 64 : UMMA_K_BYTES * 8 / kNumElemBits;
    constexpr uint32_t UMMA_A_K_BYTES = UMMA_K * kNumElemBits / 8;
    constexpr uint32_t UMMA_B_K_BYTES = kPackedFP4Weights ? UMMA_K / 2 : UMMA_A_K_BYTES;
    // UMMAs sharing one SF word, capped at one K block: when the word is narrower than the block
    // (FP4 activations, `kSFChunkK < BLOCK_K`) it covers `kSFChunkK / UMMA_K` UMMAs; when it is wider
    // (blockwise-128, reused across four blocks) each block still issues its own `BLOCK_K / UMMA_K`.
    constexpr uint32_t kNumMMAsPerSFChunk = math::constexpr_min(kSFChunkK, BLOCK_K) / UMMA_K;
    constexpr uint32_t kNumRoutedBTxTiles = (kIsFP4Acts or kIsWeightFP8 or kPackedFP4Weights) ? 2 : 1;
    constexpr bool kSplitSharedK = kPackedFP4Weights and kHasShared;
    constexpr uint32_t SHARED_BLOCK_K = kSplitSharedK ? BLOCK_K / 2 : BLOCK_K;
    constexpr uint32_t WEIGHT_BLOCK_K_BYTES = kPackedFP4Weights ? BLOCK_K / 2 : BLOCK_K_BYTES;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K_BYTES % UMMA_BLOCK_K_BYTES == 0, "Invalid block K");
    DG_STATIC_ASSERT(kNumMMAsPerSFChunk == (kPackedFP4Weights ? 2u : kIsNVFP4 ? 1u : kIsMXFP4 ? 2u : 4u), "Invalid SF chunking");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    // Split shared K blocks are 64-byte rows. Packed weights use one swizzle atom per row.
    constexpr uint32_t kSwizzleK64Mode = 64;
    constexpr uint32_t kPackedWeightSwizzle = BLOCK_K == 256 ? 128 : 64;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Every M block's activations are reused across all N clusters of L1 and L2
    constexpr uint64_t kActsCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_LAST);

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;
    // Prefetch so the TMEM stage is released earlier, keeping the epilogue off the critical path
    constexpr uint32_t kNumEpiPrefetchStages = BLOCK_M == 240 ? 1 : 0;
    constexpr uint32_t ATOM_M = 8;
    // Blockwise-128 L2 activations merge the amax across the whole cluster, one 16-byte slot per
    // (warpgroup, store-block parity, atom, lane)
    constexpr uint32_t kAmaxExchangeWGs = kL2AmaxPer128 ? kNumEpilogueWarpgroups : 1u;
    constexpr uint32_t kAmaxExchangeAtoms = kL2AmaxPer128 ? STORE_BLOCK_M_L1 / ATOM_M : 1u;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // NOTES: FP8 CD output for L1 (2 TMA stages; BLOCK_N/2 gated, BLOCK_N non-gated), BF16 output for L2 (no TMA, a single stage)
    constexpr uint32_t L1_OUT_BLOCK_N_BYTES = L1_OUT_BLOCK_N * kNumElemBits / 8;
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M_L1 / 2; // float2

    struct SharedStorage {
        union alignas(kSharedMemoryAlignment) {
            uint32_t expert_token_count[kNumExperts];
            // NOTES: the SIMT pull goes through registers, so it needs no send buffer
            uint8_t dispatch_send_buffer[kNumDispatchWarps][kUseSimtPull ? 16 : kNumBytesPerPull * kNumPullTokens];
        };
        union {
            alignas(kSharedMemoryAlignment) uint8_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M_L1 * L1_OUT_BLOCK_N_BYTES];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M_L2 * BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumActStages][LOAD_BLOCK_M * BLOCK_K_BYTES];
        alignas(kSharedMemoryAlignment) b_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * WEIGHT_BLOCK_K_BYTES];
        uint32_t smem_sfa[kNumActStages][SF_BLOCK_M * kNumSFWordsPerStage];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * kNumSFWordsPerStage];
        float2 amax_reduction[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        // Only with split rings; takes no shared memory otherwise
        [[no_unique_address]] ActRingBarriers<kSplitRings ? kNumActStages : 0> act_ring;
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
        // Cross-CTA amax exchange for blockwise-128 L2 activations: the peer stores its 64-column max into
        // our slots. Two barriers ping-pong with the two buffers so the peer never double-fills one phase.
        Barrier amax_exchange_barriers[kAmaxExchangeWGs][2];
        alignas(16) float4 amax_exchange[kAmaxExchangeWGs][2][kAmaxExchangeAtoms][4];
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, dispatch_barriers);
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Send buffers
    constexpr auto pull_layout = layout::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::Buffer(
        pull_layout, kNumDispatchWarps, kUseSimtPull ? 1 : kNumPullTokens,
        static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Validate mainloop plan and tensor memory columns (already computed above).
#if defined(__CUDA_ARCH__)
    DG_STATIC_ASSERT(is_mega_moe_mainloop_valid(kMainloop, get_compiled_sm10x_arch(), kMmaKind, not kIsWeightFP8,
                                                BLOCK_M, BLOCK_K, kGranK, kNumStages),
                     "The MegaMoE mainloop does not apply to this arch, MMA kind, tiling or pipeline");
#endif
    constexpr bool kStageBothScales = kUseLowLatencyPath and kPackedFP4Weights and
        not kUseShuffledWeights and not kUseInterleavedWeights and
        BLOCK_M <= 32u and kNumSFWordsPerStage == 2u and kNumSFStagesPerLoad == 1u and
        (kNumAccumTmemCols + 2u * kNumSFColsPerSlot <= kNumTmemCols);
    using Allocator = cute::conditional_t<kMainloopPlan.use_exclusive_tmem, ptx::Allocator2SmExclusive, ptx::Allocator2Sm>;
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= kMainloopPlan.max_tmem_cols, "Invalid tensor memory columns");

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;

    // Publish decode routes before the cluster waits for tensor memory allocation.
    // The dispatch warps clear only their own histogram. A separate warp fences
    // the input while they count, then joins them before any peer sees a count.
    if constexpr (kUseLowLatencyPath) {
        cudaGridDependencySynchronize();
        // Register each CTA pair while the dispatch warps are still publishing
        // routes. Use a warp outside both the histogram and its fence.
        if constexpr (kNumLocalityDomains > 1) {
            if (is_leader_cta and thread_idx == kNumDispatchThreads + 32)
                ptx::red_add(workspace.get_sched_cluster_count_ptr() + sm_locality_domains[ptx::get_sm_idx()], 1u);
        }
        workspace.dispatch_parity = workspace.signals->dispatch_parity & 1u;
        const uint32_t part = kNumSMs - sm_idx - 1;
        if (part < kSendSMs) {
            if (warp_idx == kNumDispatchWarps) {
                if (lane_idx == 0)
                    ptx::fence_acq_rel_sys();
                ptx::sync_unaligned(kNumDispatchThreads + 32, kDispatchWithEpilogueBarrierIdx);
            } else if (warp_idx < kNumDispatchWarps) {
                constexpr uint32_t kExperts = kNumExperts / kSendSMs;
                constexpr bool kPack = kInlineRoutes and kSendSMs >= 4;
                // A sender owns one slice of the shared histogram. Use three
                // spare slices for the first three routes to each expert.
                DG_STATIC_ASSERT(not kPack or layout::kMaxExtendedDispatchTokens * kNumTopk <= 1024,
                                 "Each inline route must fit in 10 bits");
                auto* const indices = shared_storage.expert_token_count + kExperts;
                constexpr uint32_t kMaxTokens = kInlineRoutes ?
                    layout::kMaxExtendedDispatchTokens : layout::kMaxFastDispatchTokens;
                constexpr uint32_t kRouteIters = kDispatchMode == MegaMoEDispatchMode::SingleRound ? 1 :
                    math::constexpr_ceil_div(kMaxTokens * kNumTopk, kNumDispatchThreads);
                uint32_t routes[kRouteIters];
                const auto ids = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>();
                #pragma unroll
                for (uint32_t i = 0; i < kRouteIters; ++ i) {
                    const uint32_t idx = i * kNumDispatchThreads + thread_idx;
                    routes[i] = idx < num_tokens * kNumTopk ? static_cast<uint32_t>(ids[idx]) : ~0u;
                }
                for (uint32_t i = thread_idx; i < kExperts; i += kNumDispatchThreads)
                    shared_storage.expert_token_count[i] = 0;
                ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Low 12 bits count up to 1024 routes. The upper bits sum one-based
                // indices. A count of one lets us send the index with the count.
                constexpr uint32_t kCountMask = (1u << 12) - 1;
                DG_STATIC_ASSERT(kMaxTokens * kNumTopk <= kCountMask, "Decode count overflow");
                const uint32_t begin = part * kExperts;
                uint32_t slots[kRouteIters];
                #pragma unroll
                for (uint32_t i = 0; i < kRouteIters; ++ i) {
                    const uint32_t e = routes[i] - begin;
                    const uint32_t idx = i * kNumDispatchThreads + thread_idx;
                    if (e < kExperts) {
                        const uint32_t prev = atomicAdd_block(shared_storage.expert_token_count + e, 1u | ((idx + 1u) << 12));
                        slots[i] = prev & kCountMask;
                        if (kPack and slots[i] < 3)
                            indices[slots[i] * kExperts + e] = idx;
                    }
                }
                ptx::sync_unaligned(kNumDispatchThreads + 32, kDispatchWithEpilogueBarrierIdx);

                constexpr uint32_t kCounts = math::constexpr_ceil_div(kExperts, kNumDispatchThreads);
                uint32_t counts[kCounts] = {};
                #pragma unroll
                for (uint32_t j = 0; j < kCounts; ++ j) {
                    const uint32_t i = thread_idx + j * kNumDispatchThreads;
                    if (i < kExperts)
                        counts[j] = shared_storage.expert_token_count[i];
                }
                // A wide single-sender histogram has several rounds of remote
                // atomics. Issue the source indices and each rank's count first
                // so the pull warps can make progress during those rounds.
                constexpr bool kIndicesFirst = kDispatchMode == MegaMoEDispatchMode::SingleRound and kCounts > kNumDispatchWarps;
                const auto send_indices = [&]() {
                    #pragma unroll
                    for (uint32_t i = 0; i < kRouteIters; ++ i) {
                        const auto e = routes[i];
                        if (e - begin < kExperts and (shared_storage.expert_token_count[e - begin] & kCountMask) > (kPack ? 3 : 1)) {
                            auto ptr = workspace.get_src_token_topk_idx_ptr(e % kNumExpertsPerRank, sym_buffer.rank_idx, slots[i]);
                            ptx::st_relaxed_sys(sym_buffer.map(ptr, e / kNumExpertsPerRank), i * kNumDispatchThreads + thread_idx + 1u);
                        }
                    }
                };
                if constexpr (kIndicesFirst)
                    send_indices();

                // Otherwise start the scheduler as soon as possible. Pullers
                // separately acquire each source count and poll non-singleton slots.
                #pragma unroll
                for (uint32_t j = 0; j < kCounts; ++ j) {
                    const uint32_t i = thread_idx + j * kNumDispatchThreads;
                    if (i < kExperts) {
                        const uint32_t rank = (begin + i) / kNumExpertsPerRank;
                        const uint32_t local_e = (begin + i) % kNumExpertsPerRank;
                        const uint32_t n = counts[j] & kCountMask;
                        // Bits 32 and 33 retain the combine protocol. The 30
                        // remaining bits hold up to three 10-bit route indices.
                        // Add one to reserve zero for out-of-line routes. The
                        // all-ones payload cannot occur since slots are distinct.
                        uint64_t payload = n == 1 ? counts[j] >> 12 : 0;
                        if (kPack and n >= 2 and n <= 3) {
                            const uint32_t pair = indices[i] | (indices[kExperts + i] << 10);
                            payload = 1u + (pair | (n == 3 ? indices[2 * kExperts + i] << 20 : 0));
                        }
                        const auto send_count = [&]() {
                            ptx::st_relaxed_sys(sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, local_e), rank),
                                                kCountTag | (payload << 34) | n);
                        };
                        if constexpr (kIndicesFirst)
                            send_count();
                        ptx::red_add_relaxed_sys(sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(local_e), rank),
                                                kRankArrival | n);
                        if constexpr (not kIndicesFirst)
                            send_count();
                    }
                }
                if constexpr (not kIndicesFirst)
                    send_indices();
            }
        }

        // Warm the local input while senders publish the route counts. Each CTA
        // prefetches up to 4 KiB for the subsequent peer reads.
        if (warp_idx == kNumDispatchWarps + kNumMMANonEpilogueWarps) {
            const auto input = buffer.input_token_buffer.get_data_buffer(0).get_base_ptr<uint4>();
            const uint32_t line = blockIdx.x * 32 + lane_idx;
            if (line < num_tokens * (kNumHiddenTokenBytes / 128))
                asm volatile("prefetch.global.L2 [%0];" :: "l"(input + line * 8) : "memory");
        }
    }

    // Early pre-`cluster_sync` dispatch next to shared experts: histogram, fence (unless pushing), counts, source indices,
    // and optional rotated deduplicated sender-push on idle CTAs while `SharedLinear1` CTAs proceed directly to setup.
    if constexpr (kEarlyDispatch) {
        cudaGridDependencySynchronize();
        if constexpr (kNumLocalityDomains > 1) {
            if (is_leader_cta and thread_idx == kNumDispatchThreads + 32)
                ptx::red_add(workspace.get_sched_cluster_count_ptr() + sm_locality_domains[ptx::get_sm_idx()], 1u);
        }
        if constexpr (kDropTrailingBarrier or kCombineMode == MegaMoECombineMode::Atomic)
            workspace.dispatch_parity = workspace.signals->dispatch_parity & 1u;

        constexpr uint32_t kNumSenders = kSingleRound ? 1u : kNumRanks;
        constexpr uint32_t kNumSenderExperts = kNumExperts / kNumSenders;
        const uint32_t sender_idx = kNumSMs - sm_idx - 1u;
        const bool do_push_runtime =
            kAlwaysPushSingleRound or (kCanPushThisMode and num_tokens <= kModeMaxPushTokens);
        if (sender_idx < kNumSenders) {
            if (not do_push_runtime and warp_idx == kNumDispatchWarps) {
                if (lane_idx == 0)
                    ptx::fence_acq_rel_sys();
                ptx::sync_unaligned(kNumDispatchThreads + 32, kDispatchWithEpilogueBarrierIdx);
            } else if (warp_idx < kNumDispatchWarps) {
                constexpr uint32_t kNumCountBits = 13u, kCountMask = (1u << kNumCountBits) - 1u;
                DG_STATIC_ASSERT(static_cast<uint32_t>(layout::kMaxSharedSentinelTokens) * kNumTopk <= kCountMask,
                                 "Early dispatch count overflow");
                const uint64_t eff_count_tag = do_push_runtime ? (kCountTag | kPushRankBit) : kCountTag;
                const uint32_t first_expert = sender_idx * kNumSenderExperts;
                const auto topk_ptr = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>();
                constexpr uint32_t kCountsPerThread = math::constexpr_ceil_div(kNumSenderExperts, kNumDispatchThreads);
                if constexpr (kSingleRound) {
                    const uint32_t route = thread_idx < num_tokens * kNumTopk ? static_cast<uint32_t>(topk_ptr[thread_idx]) : ~0u;
                    for (uint32_t i = thread_idx; i < kNumSenderExperts; i += kNumDispatchThreads)
                        shared_storage.expert_token_count[i] = 0;
                    ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);
                    uint32_t slot = 0;
                    if (const uint32_t e = route - first_expert; route < kNumExperts and e < kNumSenderExperts)
                        slot = atomicAdd_block(shared_storage.expert_token_count + e,
                                               1u | ((thread_idx + 1u) << kNumCountBits)) & kCountMask;
                    if (do_push_runtime)
                        ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);
                    else
                        ptx::sync_unaligned(kNumDispatchThreads + 32, kDispatchWithEpilogueBarrierIdx);

                    #pragma unroll
                    for (uint32_t j = 0; j < kCountsPerThread; ++ j) {
                        if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kNumSenderExperts) {
                            const uint32_t dst_rank = (first_expert + i) / kNumExpertsPerRank;
                            const uint32_t local_e = (first_expert + i) % kNumExpertsPerRank;
                            const uint32_t value = shared_storage.expert_token_count[i];
                            const uint64_t count = value & kCountMask;
                            const uint64_t single = kInlineSingletons and count == 1u ? value >> kNumCountBits : 0u;
                            ptx::red_add_relaxed_sys(
                                sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(local_e), dst_rank), kRankArrival | count);
                            ptx::st_relaxed_sys(sym_buffer.map(
                                workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, local_e), dst_rank),
                                eff_count_tag | (single << 34) | count);
                        }
                    }
                    if (route < kNumExperts and route - first_expert < kNumSenderExperts) {
                        if (not (kInlineSingletons and (shared_storage.expert_token_count[route - first_expert] & kCountMask) == 1u)) {
                            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                                route % kNumExpertsPerRank, sym_buffer.rank_idx, slot);
                            ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, route / kNumExpertsPerRank), thread_idx + 1u);
                        }
                    }
                    ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);
                } else {
                    DG_STATIC_ASSERT(2u * kNumSenderExperts <= kNumExperts, "MultiRound sender slice needs scratch space");
                    const uint32_t total_routes = num_tokens * kNumTopk;
                    #pragma unroll
                    for (uint32_t j = 0; j < kCountsPerThread; ++ j) {
                        if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kNumSenderExperts)
                            shared_storage.expert_token_count[i] = 0;
                    }
                    ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);
                    for (uint32_t idx = thread_idx; idx < total_routes; idx += kNumDispatchThreads) {
                        const uint32_t r = static_cast<uint32_t>(__ldg(topk_ptr + idx));
                        if (const uint32_t e = r - first_expert; r < kNumExperts and e < kNumSenderExperts)
                            atomicAdd_block(shared_storage.expert_token_count + e,
                                            1u | ((idx + 1u) << kNumCountBits));
                    }
                    if (do_push_runtime)
                        ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);
                    else
                        ptx::sync_unaligned(kNumDispatchThreads + 32, kDispatchWithEpilogueBarrierIdx);

                    uint32_t saved_values[kCountsPerThread] = {};
                    #pragma unroll
                    for (uint32_t j = 0; j < kCountsPerThread; ++ j) {
                        if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kNumSenderExperts) {
                            saved_values[j] = shared_storage.expert_token_count[i];
                            const uint32_t cnt = saved_values[j] & kCountMask;
                            const uint32_t dst_rank = (first_expert + i) / kNumExpertsPerRank;
                            const uint32_t local_e = (first_expert + i) % kNumExpertsPerRank;
                            ptx::red_add_relaxed_sys(
                                sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(local_e), dst_rank), kRankArrival | cnt);
                            shared_storage.expert_token_count[kNumSenderExperts + i] = cnt;
                            shared_storage.expert_token_count[i] = 0;
                        }
                    }
                    const bool indices_before_counts = num_tokens > 96u;
                    const auto publish_counts = [&]() {
                        #pragma unroll
                        for (uint32_t j = 0; j < kCountsPerThread; ++ j) {
                            if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kNumSenderExperts) {
                                const uint32_t dst_rank = (first_expert + i) / kNumExpertsPerRank;
                                const uint32_t local_e = (first_expert + i) % kNumExpertsPerRank;
                                const uint64_t count = saved_values[j] & kCountMask;
                                const uint64_t single = kInlineSingletons and count == 1u ? saved_values[j] >> kNumCountBits : 0u;
                                ptx::st_relaxed_sys(sym_buffer.map(
                                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, local_e), dst_rank),
                                    eff_count_tag | (single << 34) | count);
                            }
                        }
                    };
                    if (not indices_before_counts)
                        publish_counts();
                    ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);

                    for (uint32_t idx = thread_idx; idx < total_routes; idx += kNumDispatchThreads) {
                        const uint32_t r = static_cast<uint32_t>(__ldg(topk_ptr + idx));
                        if (const uint32_t e = r - first_expert; r < kNumExperts and e < kNumSenderExperts) {
                            if (kInlineSingletons and shared_storage.expert_token_count[kNumSenderExperts + e] == 1u)
                                continue;
                            const uint32_t slot = atomicAdd_block(shared_storage.expert_token_count + e, 1u);
                            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                                r % kNumExpertsPerRank, sym_buffer.rank_idx, slot);
                            ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, r / kNumExpertsPerRank), idx + 1u);
                        }
                    }
                    if (indices_before_counts) {
                        ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);
                        publish_counts();
                    }
                    ptx::sync_unaligned(kNumDispatchThreads, kDispatchBarrierIdx);
                }
            }
        } else if constexpr (kCanPushThisMode) {
            if (do_push_runtime and sm_idx >= kFirstPushSM and sm_idx < kFirstPushSM + kModePushCTAs and warp_idx < kNumDispatchWarps) {
                const uint32_t pair_id = (sm_idx - kFirstPushSM) * kNumDispatchWarps + warp_idx;
                if (pair_id < kModePushPairs) {
                    const uint32_t tok = pair_id / kNumRanks;
                    const uint32_t dst_rank = (sym_buffer.rank_idx + (pair_id % kNumRanks)) % kNumRanks;
                    if (tok < num_tokens and dst_rank != sym_buffer.rank_idx) {
                        const auto topk_ptr = buffer.input_topk_idx_buffer.get_base_ptr<const int64_t>();
                        const int64_t route = lane_idx < kNumTopk ? topk_ptr[tok * kNumTopk + lane_idx] : -1;
                        const bool hit = route >= 0 and route < static_cast<int64_t>(kNumExperts) and
                            (static_cast<uint32_t>(route) / kNumExpertsPerRank) == dst_rank;
                        if (__any_sync(0xffffffff, hit)) {
                            const auto* tok_u4 = buffer.input_token_buffer.get_data_buffer(tok).get_base_ptr<const uint4>();
                            const auto* sf_u32 = buffer.input_sf_buffer.get_data_buffer(tok).get_base_ptr<const uint32_t>();
                            uint32_t raw[kCanPushThisMode ? kPushPaddedWordsPerLane : 3u] = {};
                            #pragma unroll
                            for (uint32_t j = 0; j < kPushDataUint4PerLane; ++ j) {
                                const uint4 d = tok_u4[lane_idx + j * 32];
                                raw[j * 4 + 0] = d.x;
                                raw[j * 4 + 1] = d.y;
                                raw[j * 4 + 2] = d.z;
                                raw[j * 4 + 3] = d.w;
                            }
                            #pragma unroll
                            for (uint32_t s = 0; s < kPushSFWordsPerLane; ++ s) {
                                const uint32_t sf_idx = s * 32u + lane_idx;
                                raw[kPushDataUint4PerLane * 4u + s] = sf_idx < kPushSFUint32 ? sf_u32[sf_idx] : 0u;
                            }
                            uint32_t meta = 0u;
                            if (lane_idx < kNumTopk)
                                meta = __float_as_uint(buffer.input_topk_weights_buffer.get_base_ptr<const float>()[tok * kNumTopk + lane_idx]);
                            if constexpr (kUseXScales) {
                                if (lane_idx == kNumTopk)
                                    meta = __float_as_uint(buffer.input_x_scales_buffer.get_base_ptr<const float>()[tok]);
                            }
                            raw[kPushDataUint4PerLane * 4u + kPushSFWordsPerLane] = meta;

                            auto* const remote_slot = reinterpret_cast<uint4*>(sym_buffer.map(
                                workspace.get_src_token_topk_idx_ptr(tok, sym_buffer.rank_idx, kPushWordBase), dst_rank));
                            const auto encode_push_triple = [](uint32_t w0, uint32_t w1, uint32_t w2) -> uint4 {
                                const uint32_t hi = 0x80000000u | (w0 >> 31) | ((w1 >> 31) << 1) | ((w2 >> 31) << 2);
                                return make_uint4(w0 | 0x80000000u, w1 | 0x80000000u, w2 | 0x80000000u, hi);
                            };
                            #pragma unroll
                            for (uint32_t q = 0; q < kPushEncodedUint4PerLane; ++ q) {
                                const uint4 enc = encode_push_triple(raw[q * 3 + 0], raw[q * 3 + 1], raw[q * 3 + 2]);
                                asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                                             :: "l"(remote_slot + q * 32 + lane_idx),
                                                "r"(enc.x), "r"(enc.y), "r"(enc.z), "r"(enc.w) : "memory");
                            }
                        }
                    }
                }
            }
        }
    }

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Issue FC1 prefetches after cluster arrival so the other warps can
    // initialize barriers and allocate tensor memory concurrently. Warm
    // the last K slices of the first experts in physical queue order.
    constexpr uint32_t kPrefetchSlices = kFC1Prefetch == MegaMoEFC1Prefetch::PairedSlices ? 10 : 12;
    const auto prefetch_fc1 = [&](uint32_t id, uint32_t first, uint32_t slices) {
        constexpr uint32_t kTilesN = L1_SHAPE_N / BLOCK_N;
        constexpr uint32_t kHalf = kTilesN / 2;
        const uint32_t expert = id / kTilesN;
        const uint32_t tile = id % kTilesN;
        if (expert < kNumExpertsPerRank) {
            #pragma unroll
            for (uint32_t i = 0; i < slices; ++ i)
                cute::SM90_TMA_LOAD_4D::PREFETCH::copy(
                    &tensor_map_l1_weights, (first + i) * BLOCK_K, tile % kHalf * BLOCK_N, tile / kHalf, expert);
        }
    };
    if constexpr (kFC1Prefetch != MegaMoEFC1Prefetch::None) {
        if (warp_idx == kNumDispatchWarps + 1 and cute::elect_one_sync())
            prefetch_fc1(blockIdx.x, L1_SHAPE_K / BLOCK_K - kPrefetchSlices, kPrefetchSlices);
    }

    // Initialization
    if (warp_idx == 0 and not kUseLowLatencyPath and not kEarlyDispatch) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            ptx::st_shared_bulk(
                shared_storage.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(kSplitRings ? 2 : 2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            if constexpr (kSplitRings) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumActStages; ++ i) {
                    shared_storage.act_ring.full[i].init(2);
                    shared_storage.act_ring.empty[i].init(1);
                }
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
            if constexpr (kL2AmaxPer128) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumEpilogueWarpgroups; ++ i)
                    for (uint32_t j = 0; j < 2; ++ j)
                        shared_storage.amax_exchange_barriers[i][j].init(1);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    if constexpr (not kUseLowLatencyPath and not kEarlyDispatch) {
        cudaGridDependencySynchronize();
        if constexpr (kDropTrailingBarrier or kCombineMode == MegaMoECombineMode::Atomic)
            workspace.dispatch_parity = workspace.signals->dispatch_parity & 1u;
    }
    const uint32_t tmem_base = ptx::ld_shared(&shared_storage.tmem_ptr_in_smem);

    // Decode dispatch shares counts in physical expert order.
    auto scheduler = sched::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks, kNumLocalityDomains,
        kNumSharedExperts,
        /*kEnableLPTSwizzle=*/not kUseLowLatencyPath and not kHasShared and not kUseL1Lead,
        /*kL1Lead=*/kUseL1Lead,
        /*kUseLowLatencyPath=*/kUseLowLatencyPath,
        /*kArrivalsPerRank=*/1,
        /*kSharedL2Last=*/kSharedL2Last>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos
    );

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // With split rings, the activations cycle through their own (shorter) ring: they come from L2 and their loads
    // complete much earlier than the HBM reads of the weights, which get the shared memory saved.
    // The MMA warp tracks both rings; the activation load warp only walks its own ring with `stage_idx` / `phase`
    uint32_t act_stage_idx = 0, act_phase = 0;
    auto advance_act_stage = [&]() {
        act_stage_idx = act_stage_idx == kNumActStages - 1 ? 0 : act_stage_idx + 1;
        act_phase ^= act_stage_idx == 0;
    };

    // Epilogue barrier indices
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
    constexpr uint32_t kRMSNormBarrierStartIdx = kEpilogueWGBarrierStartIdx + kNumEpilogueWarpgroups;
    DG_STATIC_ASSERT(kRMSNormBarrierStartIdx + kNumEpilogueWarps / 2 <= 16, "Too many named barriers");
    DG_STATIC_ASSERT(not kIsOutputFP32 or not kBroadcastY, "A broadcast `y` is BF16");
    DG_STATIC_ASSERT(not kIsOutputMXFP8 or not kIsOutputFP32, "Output cannot be both FP32 and MXFP8");
    DG_STATIC_ASSERT(not kIsOutputMXFP8 or not kBroadcastY, "A broadcast `y` is BF16");
    DG_STATIC_ASSERT(not kIsOutputMXFP8 or not kUseFp8Combine, "MXFP8 output requires BF16 combine");
    DG_STATIC_ASSERT(not kWithResidual or not kBroadcastY, "Residual add does not support broadcast `y`");
    DG_STATIC_ASSERT(not kWithResidual or not kIsOutputFP32, "Residual add does not support FP32 `y`");
    DG_STATIC_ASSERT(not kWithResidual or not kUseFp8Combine, "Residual add requires BF16 combine");
    DG_STATIC_ASSERT(not kWithExtraResidual or kWithResidual, "`extra_residual` requires `residual`");
    DG_STATIC_ASSERT(not kWriteResidualOut or kWithResidual, "`residual_out` requires `residual`");

    // NVLink barrier tags
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 1;

    // Adjust registers
    // NOTES: the SIMT pull keeps a whole token slice per lane in registers, so its dispatch warps keep at least 96
    // (fewer would spill the slice and serialize the remote loads)
    // Give the scheduler and TMA warps 72 registers on the decode path.
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64 and not kUseLowLatencyPath;
    // Keep the diagnostic stack address or wide SIMT-pull token slices (>4 KiB) in registers without spilling.
    constexpr bool kUseMoreDispatchRegisters =
        (kUseReLU2 and kBroadcastY) or (kUseSimtPull and kNumHiddenTokenBytes > 4096u);
    constexpr uint32_t kNumDispatchRegisters = kUseMoreDispatchRegisters ? (BLOCK_M >= 192 ? 112 : 128) :
                                             (kUseMoreEpilogueRegisters and not kUseSimtPull) ? 48 : 96;
    constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 72;
    constexpr uint32_t kNumEpilogueRegisters = kUseMoreDispatchRegisters ?
                                             (kUseMoreEpilogueRegisters ? 168 : 152) + (BLOCK_M >= 192 ? 8 : 0) :
                                             kUseMoreEpilogueRegisters ? (kUseSimtPull ? 184 : 208) : 168;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Combine: a token row is reduced in 1, 2, or 4 chunks; 2 load stages per warp
    // NOTES: restrict on both smem and register
    constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
    // FP8 expansion gives each lane two adjacent vectors; staging coalesces the NVLink stores.
    constexpr bool kStageFp8Broadcast = kUseReLU2 and kUseFp8Combine and kBroadcastY;
    constexpr uint32_t kNumChunkSlots = kStageFp8Broadcast ? 3 : 2;
    constexpr uint32_t kNumMaxRegistersForBuffer = kHidden >= 8192u ? 64u : 128u;
    constexpr uint32_t kNumRMSWeightsSmemBytes = (kWithRMSNorm and (kIsOutputFP32 or kUseFp8Combine)) ? kHidden * sizeof(float) : 0;
    constexpr uint32_t kCombineChunkAlignElems = kUseFp8Combine ? 512u : 256u;
    constexpr bool kCombineChunk1Valid =
        (kHidden % kCombineChunkAlignElems == 0) and
        (kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes);
    constexpr bool kCombineChunk2Valid =
        (kHidden % 2 == 0) and ((kHidden / 2) % kCombineChunkAlignElems == 0) and
        (kNumChunkSlots * kNumEpilogueWarps * (kNumHiddenBytes / 2) + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes);
    constexpr bool kCombineChunk4Valid =
        (kHidden % 4 == 0) and ((kHidden / 4) % kCombineChunkAlignElems == 0) and
        (kNumChunkSlots * kNumEpilogueWarps * (kNumHiddenBytes / 4) + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes);
    constexpr uint32_t kNumMaxCombineRegs =
        (kBroadcastY and kNumEpilogueRegisters <= 184u) ? 64u : kNumMaxRegistersForBuffer;
    constexpr uint32_t kNumCombineChunks =
        (kCombineChunk1Valid and kHidden <= 32 * kNumMaxCombineRegs) ? 1u :
        (kCombineChunk2Valid and (kHidden / 2) <= 32 * kNumMaxCombineRegs) ? 2u :
        kCombineChunk4Valid ? 4u : kCombineChunk2Valid ? 2u : 1u;
    DG_STATIC_ASSERT(kCombineChunk1Valid or kCombineChunk2Valid or kCombineChunk4Valid,
                     "No valid combine chunk count satisfies alignment and SMEM budget");

    // A one-chunk BF16 combine computes each slot's post-expert norm from the row it loads into shared memory
    // NOTES: its weight follows the load buffers, between the dispatch union and `task_infos` (both may still be in use)
    constexpr uint32_t kPostNormWeightOffset = kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes;
    constexpr bool kPostNormInCombine = kWithPostExpertNorm and not kPostNormPerExpertWeight and not kUseFp8Combine and kNumCombineChunks == 1 and
        (not kPostNormHasWeight or
         (kPostNormWeightOffset >= offsetof(SharedStorage, smem_d) and
          kPostNormWeightOffset + kHidden * sizeof(float) <= offsetof(SharedStorage, task_infos) and
          kPostNormWeightOffset + kHidden * sizeof(float) + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes));

    // Weight-first folds the producing rank's `post_expert_norm_weight` into the sum of
    // squares, so that weight must be identical on every rank.
    constexpr bool kFusedPostNormPartials = kWithPostExpertNorm and not kPostNormInCombine and
        (not kUseFp8Combine or kPostNormPerExpertWeight);

    // Decode has no shared experts. Select FC1 or FC2 outside the TMA loops
    // so each has a fixed K trip count and tensor maps. Keep the general
    // path dynamic and consume exactly one scheduler entry per task.
    const auto for_each_tma_task = [&](auto&& issue) {
        task_info_t task;
        while (scheduler.get_next_task(task)) {
            if constexpr (kUseLowLatencyPath) {
                if (task.block_phase == sched::BlockPhase::Linear1)
                    issue(task, sched::BlockPhase::Linear1, L1_SHAPE_K, L1_SHAPE_N);
                else
                    issue(task, sched::BlockPhase::Linear2, L2_SHAPE_K, L2_SHAPE_N);
            } else {
                issue(task, task.block_phase, task.shape_k, task.shape_n);
            }
        }
    };

    // A peer can be using the general path even when this rank uses sentinel combine.
    // Read its protocol before the grid arrival lets another CTA reset the count.
    const auto needs_combine_signal = [&](uint32_t peer) {
        if (sm_idx != 0 or peer >= kNumRanks)
            return false;
        if constexpr (kCanUseSentinel) {
            const auto ptr = workspace.get_expert_recv_count_ptr(peer, 0);
            uint64_t value;
            while (((value = ptx::ld_volatile(ptr)) >> 32) == 0);
            return value < kSentinelCountTag;
        }
        return true;
    };
    const auto signal_peer = [&](uint32_t peer) {
        ptx::red_add_rel_sys(sym_buffer.map(workspace.get_combine_ready_count_ptr(sym_buffer.rank_idx), peer), uint64_t(1));
    };

    constexpr uint32_t kLanesPerPair = 4;
    constexpr uint32_t kPairsPerCTA = kNumDispatchThreads / kLanesPerPair;
    constexpr uint32_t kCleanCTAs = math::constexpr_min(kNumSMs - 1u, math::constexpr_ceil_div(kNumExperts, kPairsPerCTA));
    // CTA 0 and the following kCleanCTAs own workspace cleanup. After the
    // local FC2 handoff the other dispatch warps can reduce disjoint stripes
    // of the output without waiting for those CTAs or for another grid sync.
    constexpr bool kShareCombine = kUseLowLatencyPath and BLOCK_M >= 64u and kNumSMs > 1u + kCleanCTAs;
    constexpr uint32_t kHelperCTAs = kShareCombine ? (kNumSMs - 1u - kCleanCTAs) : 0u;
    constexpr uint32_t kEpilogueWorkers = kNumSMs * kNumEpilogueWarps;
    constexpr uint32_t kNumCombineWarps = kEpilogueWorkers + kHelperCTAs * kNumDispatchWarps;
    const auto combine_stripes = [&](const uint32_t worker) {
        if constexpr (kCombineMode == MegaMoECombineMode::Sentinel) {
            // Use two vectors per lane on larger tiles to avoid an extra pass.
            // A vector store can arrive one word at a time. Check all words,
            // consume in slot order to match TMA combine, then clear the slot
            // before the next launch can publish this rank's routes.
            constexpr uint32_t kVectors = kShareCombine and BLOCK_M >= 96 and kHidden % 512 == 0 ? 2 : 1;
            constexpr uint32_t kStripes = kHidden / (256 * kVectors);
            for (uint32_t stripe = worker; stripe < num_tokens * kStripes; stripe += kNumCombineWarps) {
                const uint32_t token = stripe / kStripes;
                const uint32_t base = stripe % kStripes * (32 * kVectors) + lane_idx;
                const auto ids = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>() + token * kNumTopk;
                // The shared experts' row always arrives
                const uint32_t mask = __ballot_sync(0xffffffff, lane_idx < kNumTopk and ids[lane_idx] >= 0) |
                    (kHasShared ? 1u << kNumTopk : 0u);

                uint4* tok_slots = nullptr;
                if constexpr (kMultiBankSharedSentinel)
                    tok_slots = combine_slot(token, 0) + base;
                uint4 values[kNumSentinelSlots][kVectors];
                comm::wait_until([&]() {
                    #pragma unroll
                    for (uint32_t s = 0; s < kNumSentinelSlots; ++ s) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kVectors; ++ i) {
                            auto& v = values[s][i];
                            if constexpr (kMultiBankSharedSentinel) {
                                asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                             : "l"(tok_slots + s * kCombineUint4PerSlot + i * 32) : "memory");
                            } else {
                                asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                             : "l"(combine_slot(token, s) + base + i * 32) : "memory");
                            }
                        }
                    }
                    // Each encoded word is unsigned and nonzero when present.
                    uint32_t ready = 0;
                    #pragma unroll
                    for (uint32_t s = 0; s < kNumSentinelSlots; ++ s) {
                        bool complete = true;
                        #pragma unroll
                        for (uint32_t i = 0; i < kVectors; ++ i) {
                            const auto v = values[s][i];
                            complete &= min(min(v.x, v.y), min(v.z, v.w)) != 0;
                        }
                        if (complete)
                            ready |= 1u << s;
                    }
                    return (ready & mask) == mask;
                }, [&]() { printf("DeepGEMM sentinel combine timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token); });

                #pragma unroll
                for (uint32_t i = 0; i < kVectors; ++ i) {
                    const uint32_t col = base + i * 32;
                    float2 acc[4] = {};
                    // Same order as the ordinary combine: the shared row first, then the selections in top-k order
                    #pragma unroll
                    for (uint32_t t = 0; t < kNumSentinelSlots; ++ t) {
                        const uint32_t s = not kHasShared ? t : (t == 0 ? kNumTopk : t - 1);
                        if (mask & (1u << s)) {
                            if constexpr (kMultiBankSharedSentinel)
                                tok_slots[s * kCombineUint4PerSlot + i * 32] = make_uint4(0, 0, 0, 0);
                            else
                                combine_slot(token, s)[col] = make_uint4(0, 0, 0, 0);
                            const auto v = values[s][i];
                            const uint4 decoded = make_uint4(v.x ^ kSentinelXor, v.y ^ kSentinelXor,
                                                             v.z ^ kSentinelXor, v.w ^ kSentinelXor);
                            #pragma unroll
                            for (uint32_t j = 0; j < 4; ++ j)
                                ptx::accumulate(acc[j], reinterpret_cast<const nv_bfloat162*>(&decoded)[j]);
                        }
                    }
                    uint4 out;
                    #pragma unroll
                    for (uint32_t j = 0; j < 4; ++ j)
                        reinterpret_cast<nv_bfloat162*>(&out)[j] = __float22bfloat162_rn(acc[j]);
                    ptx::st_evict_first(reinterpret_cast<uint4*>(y) + (stripe * kVectors + i) * 32 + lane_idx, out);
                }
            }
        }
    };

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        // Ordered before any adder: peers only pull after the expert counts, which the last SM publishes after
        // every SM has arrived
        if constexpr (kFusedPostNormPartials) {
            const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr();
            for (uint32_t i = sm_idx * kNumDispatchThreads + thread_idx;
                 i < num_tokens * kNumTopk; i += kNumSMs * kNumDispatchThreads)
                sum_sq_ptr[i] = 0.0f;
        }

        // Count the launched CTA pairs per locality domain, which the scheduler reads to size its L1 warmup
        if constexpr (not kUseLowLatencyPath and not kEarlyDispatch and kNumLocalityDomains > 1) {
            if (is_leader_cta and thread_idx == 0)
                ptx::red_add(workspace.get_sched_cluster_count_ptr() + sm_locality_domains[ptx::get_sm_idx()], 1u);
        }

        if constexpr (not kUseLowLatencyPath and not kEarlyDispatch and kDispatchMode != MegaMoEDispatchMode::General) {
            // Partitioned tail dispatch (zero global atomics, zero inter-SM sync):
            // SingleRound assigns all experts to the last SM; MultiRound assigns one rank per SM.
            // Issue `src_token_topk_idx` stores FIRST (after fence) so they land before counts arrive.
            constexpr uint32_t kNumSlices = (kDispatchMode == MegaMoEDispatchMode::SingleRound) ? 1u : kNumRanks;
            constexpr uint32_t kSliceExperts = kNumExperts / kNumSlices;
            constexpr uint32_t kCountsPerThread = math::constexpr_ceil_div(kSliceExperts, kNumDispatchThreads);
            const uint32_t rev_sm_idx = kNumSMs - 1u - sm_idx;
            const auto topk_ptr = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>();
            const uint32_t total_topk = num_tokens * kNumTopk;
            for (uint32_t slice = rev_sm_idx; slice < kNumSlices; slice += kNumSMs) {
                const uint32_t e_begin = slice * kSliceExperts;
                for (uint32_t idx = thread_idx; idx < total_topk; idx += kNumDispatchThreads) {
                    const uint32_t e_rel = static_cast<uint32_t>(static_cast<int>(topk_ptr[idx])) - e_begin;
                    if (e_rel < kSliceExperts)
                        atomicAdd_block(shared_storage.expert_token_count + e_rel, 1);
                }
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                if (thread_idx == 0)
                    ptx::fence_acq_rel_sys();
                uint32_t local_counts[kCountsPerThread] = {};
                #pragma unroll
                for (uint32_t j = 0; j < kCountsPerThread; ++ j) {
                    if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kSliceExperts) {
                        local_counts[j] = shared_storage.expert_token_count[i];
                        shared_storage.expert_token_count[i] = 0;
                    }
                }
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                for (uint32_t idx = thread_idx; idx < total_topk; idx += kNumDispatchThreads) {
                    const uint32_t e_rel = static_cast<uint32_t>(static_cast<int>(topk_ptr[idx])) - e_begin;
                    if (e_rel < kSliceExperts) {
                        const uint32_t e = e_begin + e_rel;
                        const uint32_t dst_rank = e / kNumExpertsPerRank;
                        const uint32_t local_e = e % kNumExpertsPerRank;
                        const uint32_t dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + e_rel, 1);
                        const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                            local_e, sym_buffer.rank_idx, dst_slot_idx);
                        ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, dst_rank), idx + 1);
                    }
                }
                #pragma unroll
                for (uint32_t j = 0; j < kCountsPerThread; ++ j) {
                    if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kSliceExperts) {
                        const uint32_t e = e_begin + i;
                        const uint32_t dst_rank = e / kNumExpertsPerRank;
                        const uint32_t local_e = e % kNumExpertsPerRank;
                        const uint32_t count = local_counts[j];
                        ptx::st_relaxed_sys(sym_buffer.map(
                            workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, local_e), dst_rank),
                            kCountTag | count);
                        ptx::red_add_relaxed_sys(
                            sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(local_e), dst_rank),
                            kRankArrival | count);
                    }
                }
                if constexpr (kNumSlices > kNumSMs) {
                    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                    for (uint32_t i = thread_idx; i < kSliceExperts; i += kNumDispatchThreads)
                        shared_storage.expert_token_count[i] = 0;
                    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                }
            }
        } else if constexpr (not kUseLowLatencyPath and not kEarlyDispatch) {
        // Bring one cache line per dispatch thread into L2 while peers are
        // still computing their histograms. Bound the work for large prefills.
        if constexpr (kWidePull) {
            const auto input = buffer.input_token_buffer.get_data_buffer(0).get_base_ptr<uint4>();
            const uint32_t line = sm_idx * kNumDispatchThreads + thread_idx;
            if (line < num_tokens * (kNumHiddenTokenBytes / 128))
                asm volatile("prefetch.global.L2 [%0];" :: "l"(input + line * 8) : "memory");
        }

        // Count experts' tokens
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
           atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Get SM offset. An SM without tokens for an expert leaves its counter alone
        constexpr uint32_t kNumExpertsPerDispatchThread = math::constexpr_ceil_div(kNumExperts, kNumDispatchThreads);
        uint32_t expert_send_status[kNumExpertsPerDispatchThread] = {};
        const auto for_each_thread_expert = [&](const auto& process) {
            #pragma unroll
            for (uint32_t j = 0; j < kNumExpertsPerDispatchThread; ++ j) {
                if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kNumExperts)
                    process(j, i);
            }
        };
        for_each_thread_expert([&](const uint32_t& j, const uint32_t& i) {
            if (const uint64_t num_tokens_to_expert = shared_storage.expert_token_count[i]; num_tokens_to_expert != 0)
                expert_send_status[j] = static_cast<uint32_t>(
                    ptx::atomic_add(workspace.get_expert_send_count_ptr(i), num_tokens_to_expert));
        });
        for_each_thread_expert([&](const uint32_t& j, const uint32_t& i) {
            shared_storage.expert_token_count[i] = expert_send_status[j];
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Publish indices first for wide groups so every dispatch warp can
        // help send counts. Receivers still poll each out-of-line slot.
        constexpr uint32_t kPublishThreads = kWidePull ? kNumDispatchThreads : 32;
        const auto send_indices = [&]() {
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
                const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
                const auto dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
                const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                    expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, dst_rank_idx), token_topk_idx + 1);
            });
        };
        if constexpr (kWidePull)
            send_indices();

        // Only the last arriving CTA publishes the counts. No CTA waits for another.
        if (thread_idx < kPublishThreads) {
            const auto arrival_ptr = workspace.get_dispatch_arrival_count_ptr();
            bool is_last_sm = false;
            if (thread_idx == 0) {
                is_last_sm = ptx::atomic_add_acq_rel(arrival_ptr, 1u) == kNumSMs - 1;
                if (is_last_sm)
                    *arrival_ptr = 0;
            }
            if constexpr (kWidePull) {
                // Broadcast thread zero's acquire to the dispatch warps only.
                uint32_t last;
                asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; "
                             "barrier.red.or.pred q, %2, %3, p; selp.u32 %0, 1, 0, q; }"
                             : "=r"(last) : "r"(static_cast<uint32_t>(is_last_sm)),
                               "r"(kDispatchBarrierIdx), "r"(kPublishThreads) : "memory");
                is_last_sm = last != 0;
            } else {
                __syncwarp();
                is_last_sm = __shfl_sync(0xffffffff, is_last_sm, 0);
            }
            if (is_last_sm) {
                // Load every count before the first remote write, which would otherwise serialize each load behind it
                constexpr uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExperts, kPublishThreads);
                uint32_t send_counts[kNumExpertsPerLane];
                #pragma unroll
                for (uint32_t k = 0; k < kNumExpertsPerLane; ++ k) {
                    const uint32_t i = k * kPublishThreads + thread_idx;
                    send_counts[k] = i < kNumExperts ? static_cast<uint32_t>(*workspace.get_expert_send_count_ptr(i)) : 0;
                }
                const auto for_each_expert = [&](const auto& process) {
                    #pragma unroll
                    for (uint32_t k = 0; k < kNumExpertsPerLane; ++ k) {
                        const uint32_t i = k * kPublishThreads + thread_idx;
                        if (i < kNumExperts)
                            process(i, i / kNumExpertsPerRank, i % kNumExpertsPerRank, send_counts[k]);
                    }
                };
                // Release this rank's prior input and workspace writes (including post-expert norm zeroes)
                // before publishing counts; peers acquire once per expert on `expert_recv_count`.
                ptx::fence_acq_rel_sys();
                for_each_expert([&](const uint32_t& i, const uint32_t& dst_rank_idx, const uint32_t& dst_local_expert_idx, const uint32_t& count) {
                    ptx::st_relaxed_sys(sym_buffer.map(
                        workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx),
                        kCountTag | count);
                });
                for_each_expert([&](const uint32_t& i, const uint32_t& dst_rank_idx, const uint32_t& dst_local_expert_idx, const uint32_t& count) {
                    ptx::red_add_relaxed_sys(
                        sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                        kRankArrival | count);
                });
            }
            __syncwarp();
        }

        if constexpr (not kWidePull)
            send_indices();
        }

        const uint32_t worker = sm_idx * kNumDispatchWarps + warp_idx;
        const uint32_t pull_part = (worker / kPullSpan) % kWarpsPerPull;
        const uint32_t pull_group = worker / (kWarpsPerPull * kPullSpan) * kPullSpan + worker % kPullSpan;

        constexpr bool kLeadPull = (kPullMode == MegaMoEPullMode::DirectLeading);
        constexpr bool kDedicatedPerExpert = (kPullMode == MegaMoEPullMode::PerExpert or kPullMode == MegaMoEPullMode::DirectPerExpert);
        constexpr bool kTwoRows = (kLeadDirectRows == 2u) and kLeadPull;
        constexpr uint32_t kDirectRows = kTwoRows ? 2u : 1u;
        constexpr uint32_t kDirectSlots = kNumRanks * kDirectRows;
        constexpr uint32_t kReserved = kLeadPull ? kLeadExperts * kGroups : 0u;
        DG_STATIC_ASSERT(not kLeadPull or (kGroups % 8 == 0 and kGroups >= 32), "Incomplete leading pull group");
        DG_STATIC_ASSERT(not kLeadPull or (kDirectSlots <= BLOCK_M and kDirectSlots <= kGroups),
                         "Direct slots must fit in one tile and pull round");
        bool lead = kLeadPull and pull_group < kReserved;
        uint64_t source_count = 0;
        if constexpr (kPullMode == MegaMoEPullMode::PerExpert) {
            const auto expert = pull_group / kGroups;
            if (expert < kNumExpertsPerRank and lane_idx < kNumRanks) {
                const auto ptr = workspace.get_expert_recv_count_ptr(lane_idx, expert);
                while (((source_count = ptx::ld_acq_sys(ptr)) >> 32) == 0);
            }
        }

        // Poll once per pull CTA. The senders use a disjoint set of CTAs, so this
        // shared array cannot alias a live dispatch histogram.
        if constexpr (kUseLowLatencyPath or kEarlyDispatch) {
            if (kPullMode != MegaMoEPullMode::DirectPerExpert and not lead and sm_idx < kNumPullSMs) {
                constexpr uint32_t kGroups = math::constexpr_ceil_div(kNumExpertsPerRank, 32u);
                if (warp_idx == 0) {
                    scheduler.fetch_expert_recv_count();
                    #pragma unroll
                    for (uint32_t i = 0; i < kGroups; ++ i) {
                        const uint32_t j = i * 32 + lane_idx;
                        if (j < kNumExpertsPerRank)
                            shared_storage.expert_token_count[j] = scheduler.stored_num_tokens_per_expert[i];
                    }
                }
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                #pragma unroll
                for (uint32_t i = 0; i < kGroups; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    scheduler.stored_num_tokens_per_expert[i] = j < kNumExpertsPerRank ? shared_storage.expert_token_count[j] : 0;
                }
            }
        } else {
            scheduler.fetch_expert_recv_count();
        }

        // Keep the dispatch and epilogue barrier phases in step before either can finish.
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];

        // Batched pull: lane `t` holds token `t` of the batch until the batch is full or the pull ends
        uint32_t num_pending_pulls = 0;
        uint32_t stored_rank_idx = 0, stored_src_token_topk_idx = 0, stored_src_topk_idx = 0, stored_pool_token_idx = 0, stored_num_l1_full_arrivals = 0;
        const auto flush_batched_pulls = [&]() {
            const uint32_t num_pulls = num_pending_pulls;
            const bool is_active = lane_idx < num_pulls;
            const uint32_t src_token_idx = stored_src_token_topk_idx / kNumTopk;
            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), stored_rank_idx);
            #pragma unroll
            for (uint32_t t = 0; t < kNumPullTokens; ++ t) {
                const auto src_ptr = ptx::exchange(src_base_ptr, t);
                if (t < num_pulls and cute::elect_one_sync()) {
                    ptx::tma_load_1d(smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(t).get_base_ptr(),
                                     src_ptr, pull_mbarrier, kNumBytesPerPull);
                }
                __syncwarp();
            }
            if (cute::elect_one_sync())
                ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, num_pulls * kNumBytesPerPull);
            __syncwarp();

            // Issue every remote load (weight, x_scale, SF) before any local store
            const float weight = (not kUsePowLU and is_active) ? *sym_buffer.map(
                buffer.input_topk_weights_buffer.get_base_ptr<float>() + stored_src_token_topk_idx, stored_rank_idx) : 0.0f;
            float x_scale = 0.0f;
            if constexpr (kUseXScales) {
                if (is_active)
                    x_scale = *sym_buffer.map(buffer.input_x_scales_buffer.get_base_ptr<float>() + src_token_idx, stored_rank_idx);
            }
            constexpr uint32_t kNumSFUint32 = kHidden / kSFChunkK;
            constexpr uint32_t kNumSFIters = math::constexpr_ceil_div(kNumPullTokens * kNumSFUint32, 32u);
            uint32_t pulled_sf[kNumSFIters];
            uint64_t sf_dst_idx[kNumSFIters];
            #pragma unroll
            for (uint32_t i = 0; i < kNumSFIters; ++ i) {
                const uint32_t sf_idx = i * 32 + lane_idx;
                const uint32_t t = cute::min(sf_idx / kNumSFUint32, kNumPullTokens - 1);
                const uint32_t sf_col_idx = sf_idx % kNumSFUint32;
                const uint32_t rank_idx = ptx::exchange(stored_rank_idx, t);
                const uint32_t token_idx = ptx::exchange(src_token_idx, t);
                const uint32_t pool_token_idx = ptx::exchange(stored_pool_token_idx, t);
                pulled_sf[i] = 0, sf_dst_idx[i] = ~0ull;
                if (sf_idx < num_pulls * kNumSFUint32) {
                    pulled_sf[i] = sym_buffer.map(
                        buffer.input_sf_buffer.get_data_buffer(token_idx).get_base_ptr<uint32_t>(), rank_idx)[sf_col_idx];
                    sf_dst_idx[i] = static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + get_ring_block_idx(pool_token_idx / BLOCK_M) * SF_BLOCK_M +
                        transform_sf_token_idx(pool_token_idx % BLOCK_M);
                }
            }
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            #pragma unroll
            for (uint32_t i = 0; i < kNumSFIters; ++ i) {
                if (sf_dst_idx[i] != ~0ull)
                    __stcg(local_sf_ptr + sf_dst_idx[i], pulled_sf[i]);
            }
            if (is_active) {
                const uint32_t ring_token_idx = get_ring_token_idx(stored_pool_token_idx);
                if constexpr (not kUsePowLU)
                    *buffer.l1_topk_weights_buffer.get_data_buffer(ring_token_idx).template get_base_ptr<float>() = weight;
                if constexpr (kUseXScales)
                    *buffer.l1_x_scales_buffer.get_data_buffer(ring_token_idx).template get_base_ptr<float>() = x_scale;
                *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                    {stored_rank_idx, src_token_idx, stored_src_topk_idx};
            }
            __syncwarp();

            // Store every token of the batch into its ring slot once the batch lands
            ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
            const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(get_ring_token_idx(stored_pool_token_idx)).get_base_ptr();
            #pragma unroll
            for (uint32_t t = 0; t < kNumPullTokens; ++ t) {
                const auto dst_ptr = ptx::exchange(dst_base_ptr, t);
                if (t < num_pulls and cute::elect_one_sync()) {
                    ptx::tma_store_1d(dst_ptr, smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(t).get_base_ptr(),
                                      kNumBytesPerPull);
                }
                __syncwarp();
            }
            if (cute::elect_one_sync()) {
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            }
            __syncwarp();
            if (is_active) {
                ptx::red_add_rel(workspace.get_l1_full_count_ptr(get_ring_block_idx(stored_pool_token_idx / BLOCK_M)),
                                 stored_num_l1_full_arrivals);
            }
            __syncwarp();
            num_pending_pulls = 0;
        };

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        uint32_t sentinel_ranks = 0, inline_slots = 0;
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // Rejoin the shared row loop only if the first tile of every
        // leading expert fits in the first ring wave. Otherwise a group
        // could wait on a slot it still needs to fill in the shared loop.
        const auto can_rejoin = [&]() {
            // On larger tiles there is enough remaining work to rejoin
            // even when every leading expert fits in a single tile.
            const auto rows = scheduler.stored_num_tokens_per_expert[0];
            constexpr uint32_t kLastLeadExpert = kLeadPull ? kLeadExperts - 1u : 0u;
            return (kTwoRows or __any_sync(0xffffffff, lane_idx < kLeadExperts and rows > BLOCK_M)) and
                   scheduler.get_pool_block_offset(kLastLeadExpert) < kNumRingBlocks;
        };
        const uint32_t group = pull_group % kGroups;
        const uint32_t source = kTwoRows ? group % kNumRanks : group;
        const uint32_t direct_row = kTwoRows ? group / kNumRanks : 0u;
        const auto direct_count = [](uint32_t rows) {
            return kTwoRows ? cute::min(rows, 2u) : static_cast<uint32_t>(rows != 0);
        };
        const auto count_direct_rows = [&](uint32_t rows) {
            if constexpr (kTwoRows)
                return __reduce_add_sync(0xffffffff, direct_count(rows));
            else
                return static_cast<uint32_t>(__popc(__ballot_sync(0xffffffff, rows != 0)));
        };
        // Spread rows over all pull groups when a hot expert receives more rows than its dedicated per-expert groups
        cute::conditional_t<kEarlyDispatch, bool, cute::bool_constant<kDedicatedPerExpert>> use_expert_pull{};
        if constexpr (kEarlyDispatch) {
            use_expert_pull = kDedicatedPerExpert;
            if constexpr (kPullMode == MegaMoEPullMode::PerExpert) {
                uint32_t max_num_tokens = 0;
                #pragma unroll
                for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumExpertsPerRank, 32u); ++ i)
                    max_num_tokens = cute::max(max_num_tokens, scheduler.stored_num_tokens_per_expert[i]);
                use_expert_pull = __reduce_max_sync(0xffffffff, max_num_tokens) <= kGroups;
            }
        }
        const uint32_t first_token = (use_expert_pull or lead) ? group : pull_group - kReserved;
        uint32_t stride = (use_expert_pull or lead) ? kGroups : kNumPullGroups;
        uint32_t rank_end = 0, rank_count = 0, first_rows = 0;
        if (use_expert_pull or lead) {
            current_expert_idx = pull_group / kGroups;
            if (kPullMode == MegaMoEPullMode::DirectPerExpert or lead) {
                // Reserve fixed positions per source and one round to discover
                // the overflow length. Exclude excess groups and sender CTAs.
                if (current_expert_idx < kNumExpertsPerRank)
                    expert_end_idx = kDirectSlots + stride;
            } else {
                rank_count = static_cast<uint32_t>(source_count);
                expert_end_idx = __reduce_add_sync(0xffffffff, rank_count);
                if (current_expert_idx < kNumExpertsPerRank)
                    expert_pool_block_offset = scheduler.get_pool_block_offset(current_expert_idx);
                if constexpr (kCanPushTokens)
                    inline_slots = static_cast<uint32_t>((source_count & ~kPushRankBit) >> 34);
                else
                    inline_slots = static_cast<uint32_t>(source_count >> 34);
                sentinel_ranks = __ballot_sync(0xffffffff, source_count >= kSentinelCountTag);
                if constexpr (kCanPushTokens)
                    sentinel_ranks |= __ballot_sync(0xffffffff, (source_count & kPushRankBit) != 0) << 16;
                rank_end = math::warp_inclusive_sum(rank_count, lane_idx);
            }
        } else if (kLeadPull and sm_idx < kNumPullSMs and not can_rejoin()) {
            stride -= kReserved;
        }

        for (uint32_t token_idx = first_token; use_expert_pull ? token_idx < expert_end_idx : sm_idx < kNumPullSMs;
             token_idx += stride) {
            if constexpr (kLeadPull) {
                if (lead and token_idx >= expert_end_idx) {
                    scheduler.fetch_expert_recv_count();
                    if (not can_rejoin())
                        break;
                    lead = false;
                    current_expert_idx = -1;
                    expert_end_idx = 0;
                    expert_pool_block_offset = 0;
                    // Non-reserved groups take the first positions in each stride.
                    token_idx = kNumPullGroups - kReserved + pull_group;
                    stride = kNumPullGroups;
                }
            }
            const bool direct = (kPullMode == MegaMoEPullMode::DirectPerExpert) or (kLeadPull and lead);
            const bool per_expert = use_expert_pull or direct;
            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (not per_expert and token_idx >= expert_end_idx) {
                if (++ current_expert_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                // Only the first tile is reserved. A busy expert shares
                // all subsequent tiles with the rest of the pull grid.
                const auto rows = scheduler.get_num_tokens(current_expert_idx);
                if (kLeadPull and current_expert_idx < kLeadExperts)
                    token_idx += cute::min(rows, BLOCK_M);
                expert_end_idx = expert_start_idx + rows;
            }

            // Finish all tokens
            if (current_expert_idx >= kNumExpertsPerRank) {
                if constexpr (kBatchedPull) {
                    if (num_pending_pulls > 0)
                        flush_batched_pulls();
                }
                break;
            }

            const uint32_t phys_expert_idx = scheduler.get_expert_id(current_expert_idx);
            // Load per-rank counts when expert changes
            if (not per_expert and old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    // A rank's count may land after the sum; acquire its arrival word to order remote data reads
                    uint64_t value = 0;
                    while (j < kNumRanks and ((value = ptx::ld_acq_sys(workspace.get_expert_recv_count_ptr(j, phys_expert_idx))) >> 32) == 0);
                    stored_rank_count[i] = static_cast<uint32_t>(value);
                    if constexpr (kCanPushTokens)
                        inline_slots = static_cast<uint32_t>((value & ~kPushRankBit) >> 34);
                    else
                        inline_slots = static_cast<uint32_t>(value >> 34);
                    if constexpr (kCanUseSentinel)
                        sentinel_ranks = __ballot_sync(0xffffffff, value >= kSentinelCountTag);
                    if constexpr (kCanPushTokens)
                        sentinel_ranks |= __ballot_sync(0xffffffff, (value & kPushRankBit) != 0) << 16;
                }
                __syncwarp();
            }

            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t current_rank_in_expert_idx, token_idx_in_rank;
            if (direct) {
                // In the first round each warp waits only for its source.
                // Then scan the remaining counts once and stride over the
                // overflow in rank order, even for a much larger peer batch.
                const bool first = token_idx < kDirectSlots;
                if (token_idx < kDirectSlots + stride) {
                    if (lane_idx < kNumRanks and (not first or lane_idx == source)) {
                        const auto ptr = workspace.get_expert_recv_count_ptr(lane_idx, phys_expert_idx);
                        while (((source_count = ptx::ld_acq_sys(ptr)) >> 32) == 0);
                    }
                    // All lanes consume the token after its source lane acquires the count.
                    __syncwarp();
                    inline_slots = static_cast<uint32_t>(source_count >> 34);
                    sentinel_ranks = __ballot_sync(0xffffffff, source_count >= kSentinelCountTag);
                    rank_count = static_cast<uint32_t>(source_count);
                    if (not first) {
                        first_rows = count_direct_rows(rank_count);
                        rank_count -= direct_count(rank_count);
                        rank_end = math::warp_inclusive_sum(rank_count, lane_idx);
                        expert_end_idx = kDirectSlots + ptx::exchange(rank_end, 31);
                        if constexpr (kLeadPull)
                            expert_end_idx = cute::min(expert_end_idx, kDirectSlots + BLOCK_M - first_rows);
                        if (token_idx >= expert_end_idx) {
                            if constexpr (kLeadPull)
                                continue;
                            else
                                break;
                        }
                    }
                }
                if (first) {
                    if (ptx::exchange(rank_count, source) <= direct_row)
                        continue;
                    current_rank_in_expert_idx = source;
                    token_idx_in_rank = direct_row;
                } else {
                    select_rank_prefix_scan(rank_end, rank_count, token_idx - kDirectSlots,
                                            current_rank_in_expert_idx, token_idx_in_rank);
                    token_idx_in_rank += kDirectRows;
                }
            } else if constexpr (kDedicatedPerExpert and not kEarlyDispatch) {
                select_rank_prefix_scan(rank_end, rank_count, token_idx,
                                        current_rank_in_expert_idx, token_idx_in_rank);
            } else if constexpr (kEarlyDispatch and kDedicatedPerExpert) {
                if (use_expert_pull) {
                    select_rank_prefix_scan(rank_end, rank_count, token_idx,
                                            current_rank_in_expert_idx, token_idx_in_rank);
                } else {
                    uint32_t remaining[kNumRanksPerLane];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                        remaining[i] = stored_rank_count[i];
                    uint32_t slot_idx = token_idx_in_expert, offset = 0;
                    while (true) {
                        uint32_t num_actives_in_lane = 0, min_in_lane = 0xffffffff;
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                            num_actives_in_lane += remaining[i] > 0;
                            if (remaining[i] > 0)
                                min_in_lane = cute::min(min_in_lane, remaining[i]);
                        }
                        const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                        const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);
                        const uint32_t num_round_tokens = length * num_active_ranks;
                        if (slot_idx < num_round_tokens) {
                            const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                            uint32_t num_seen_ranks = 0;
                            current_rank_in_expert_idx = 0;
                            #pragma unroll
                            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                                const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                                const uint32_t num_active_lanes = __popc(mask);
                                if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                                    current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                                num_seen_ranks += num_active_lanes;
                            }
                            token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                            break;
                        }
                        slot_idx -= num_round_tokens;
                        offset += length;
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                            remaining[i] -= cute::min(remaining[i], length);
                    }
                }
            } else if constexpr (kInlineRoutes) {
                // With one lane per source, a prefix scan locates the row
                // directly even if source counts are highly skewed.
                const uint32_t count = stored_rank_count[0];
                // The first tile places the direct rows from each source
                // ahead of all remaining rows. Keep this ordering across tiles.
                const bool spill = kLeadPull and current_expert_idx < kLeadExperts;
                const auto prefix = spill ? count_direct_rows(count) : 0u;
                const auto rows = count - (spill ? direct_count(count) : 0u);
                const auto end = math::warp_inclusive_sum(rows, lane_idx);
                select_rank_prefix_scan(end, rows, token_idx_in_expert - prefix,
                                        current_rank_in_expert_idx, token_idx_in_rank);
                token_idx_in_rank += kDirectRows * spill;
            } else {
                // Round-robin iterative min-peeling across all ranks.
                uint32_t remaining[kNumRanksPerLane];
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] = stored_rank_count[i];
                uint32_t slot_idx = token_idx_in_expert, offset = 0;
                while (true) {
                    uint32_t num_actives_in_lane = 0, min_in_lane = 0xffffffff;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        num_actives_in_lane += remaining[i] > 0;
                        if (remaining[i] > 0)
                            min_in_lane = cute::min(min_in_lane, remaining[i]);
                    }
                    const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                    const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);
                    const uint32_t num_round_tokens = length * num_active_ranks;
                    if (slot_idx < num_round_tokens) {
                        const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                        uint32_t num_seen_ranks = 0;
                        current_rank_in_expert_idx = 0;
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                            const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                            const uint32_t num_active_lanes = __popc(mask);
                            if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                                current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                            num_seen_ranks += num_active_lanes;
                        }
                        token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                        break;
                    }
                    slot_idx -= num_round_tokens;
                    offset += length;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                        remaining[i] -= cute::min(remaining[i], length);
                }
            }

            // Read source token-topk index (written by remote dispatch via NVLink, possibly after the counts)
            uint32_t src_token_topk_slot = 0;
            if constexpr (kCanUseSentinel) {
                src_token_topk_slot = ptx::exchange(inline_slots, current_rank_in_expert_idx);
                if (kInlineRoutes and src_token_topk_slot != 0)
                    src_token_topk_slot = 1u + (((src_token_topk_slot - 1u) >> (10 * token_idx_in_rank)) & 1023u);
            }
            if (src_token_topk_slot == 0) {
                const auto ptr = workspace.get_src_token_topk_idx_ptr(
                    phys_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
                while ((src_token_topk_slot = ptx::ld_volatile(ptr)) == 0);
            }
            const uint32_t src_token_topk_idx = src_token_topk_slot - 1;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;
            if constexpr (kCanUseSentinel) {
                if (sentinel_ranks & (1u << current_rank_in_expert_idx))
                    src_topk_idx |= kSentinelBit;
            }
            float pulled_x_scale = 0.0f;

            // Hidden bytes are divided into chunks
            constexpr uint32_t kNumChunks = kNumHiddenTokenBytes / kNumBytesPerPull;
            DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kNumHiddenTokenBytes, "kNumBytesPerPull must divide the token bytes");
            uint32_t token_idx_in_block = 0, pool_token_idx = 0, pool_block_idx = 0, num_l1_full_arrivals = 0;
            const auto locate_row = [&]() {
                token_idx_in_block = token_idx_in_expert % BLOCK_M;
                pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
                pool_block_idx = pool_token_idx / BLOCK_M;
                // A block's last token also accounts for its padding rows
                const bool last = direct ? token_idx_in_expert + 1 == scheduler.get_num_tokens(current_expert_idx) :
                                           token_idx + 1 == expert_end_idx;
                num_l1_full_arrivals = last ? BLOCK_M - token_idx_in_block : 1u;
            };
            if (not direct)
                locate_row();

            if constexpr (kCanPushTokens) {
                if (current_rank_in_expert_idx != sym_buffer.rank_idx and
                        ((sentinel_ranks >> 16) & (1u << current_rank_in_expert_idx))) {
                    constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
                    if constexpr (not kRingCoversFullPool) {
                        const auto l1_empty_count_target = get_ring_wave_idx(pool_block_idx) * kNumL1BlockNs;
                        if (l1_empty_count_target > 0) {
                            const auto empty_ptr = workspace.get_l1_empty_count_ptr(get_ring_block_idx(pool_block_idx));
                            while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                        }
                    }
                    auto* const push_slot = reinterpret_cast<const uint4*>(
                        workspace.get_src_token_topk_idx_ptr(src_token_idx, current_rank_in_expert_idx, kPushWordBase));
                    auto* const dst_u4 = buffer.l1_token_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<uint4>();
                    const auto decode_push_triple = [](const uint4& v, uint32_t& w0, uint32_t& w1, uint32_t& w2) {
                        w0 = (v.x & 0x7fffffffu) | ((v.w & 1u) << 31);
                        w1 = (v.y & 0x7fffffffu) | ((v.w & 2u) << 30);
                        w2 = (v.z & 0x7fffffffu) | ((v.w & 4u) << 29);
                    };
                    constexpr uint32_t kEffPushEncoded = kCanPushTokens ? kPushEncodedUint4PerLane : 1u;
                    constexpr uint32_t kEffPushDataU4 = kCanPushTokens ? kPushDataUint4PerLane : 0u;
                    constexpr uint32_t kNumFullPushChunks = (kEffPushEncoded - 1u) / 8u;
                    constexpr uint32_t kTailPushEncoded = kEffPushEncoded - kNumFullPushChunks * 8u;
                    constexpr uint32_t kTailPushDataUint4 = kEffPushDataU4 - kNumFullPushChunks * 6u;
                    DG_STATIC_ASSERT(not kCanPushTokens or
                                     (kNumFullPushChunks * 6u <= kPushDataUint4PerLane and
                                      kTailPushEncoded >= 1u and kTailPushEncoded <= 8u),
                                     "Invalid push chunk geometry");
                    #pragma unroll
                    for (uint32_t c = 0; c < kNumFullPushChunks; ++ c) {
                        uint4 pkt[8];
                        uint32_t ok;
                        do {
                            ok = 0x80000000u;
                            #pragma unroll
                            for (uint32_t q = 0; q < 8; ++ q) {
                                uint4 v;
                                asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                             : "l"(push_slot + (c * 8 + q) * 32 + lane_idx) : "memory");
                                pkt[q] = v;
                                ok &= (v.x & v.y) & (v.z & v.w);
                            }
                        } while (not __all_sync(0xffffffff, ok != 0));
                        uint32_t w[24];
                        #pragma unroll
                        for (uint32_t q = 0; q < 8; ++ q)
                            decode_push_triple(pkt[q], w[q * 3 + 0], w[q * 3 + 1], w[q * 3 + 2]);
                        #pragma unroll
                        for (uint32_t j = 0; j < 6; ++ j)
                            dst_u4[lane_idx + (c * 6 + j) * 32] =
                                make_uint4(w[j * 4 + 0], w[j * 4 + 1], w[j * 4 + 2], w[j * 4 + 3]);
                    }

                    uint4 pkt_tail[kTailPushEncoded];
                    uint32_t ok_tail;
                    do {
                        ok_tail = 0x80000000u;
                        #pragma unroll
                        for (uint32_t q = 0; q < kTailPushEncoded; ++ q) {
                            uint4 v;
                            asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                         : "l"(push_slot + (kNumFullPushChunks * 8 + q) * 32 + lane_idx) : "memory");
                            pkt_tail[q] = v;
                            ok_tail &= (v.x & v.y) & (v.z & v.w);
                        }
                    } while (not __all_sync(0xffffffff, ok_tail != 0));
                    uint32_t w_tail[kTailPushEncoded * 3u];
                    #pragma unroll
                    for (uint32_t q = 0; q < kTailPushEncoded; ++ q)
                        decode_push_triple(pkt_tail[q], w_tail[q * 3 + 0], w_tail[q * 3 + 1], w_tail[q * 3 + 2]);
                    #pragma unroll
                    for (uint32_t j = 0; j < kTailPushDataUint4; ++ j)
                        dst_u4[lane_idx + (kNumFullPushChunks * 6 + j) * 32] =
                            make_uint4(w_tail[j * 4 + 0], w_tail[j * 4 + 1], w_tail[j * 4 + 2], w_tail[j * 4 + 3]);

                    const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
                    const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
                    const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                        transform_sf_token_idx(token_idx_in_block);
                    #pragma unroll
                    for (uint32_t s = 0; s < kPushSFWordsPerLane; ++ s) {
                        const uint32_t sf_idx = s * 32u + lane_idx;
                        if (sf_idx < kPushSFUint32)
                            __stcg(local_sf_ptr + static_cast<uint64_t>(sf_idx) * kNumSFRingTokens + sf_ring_token_idx,
                                   w_tail[kTailPushDataUint4 * 4u + s]);
                    }

                    constexpr uint32_t kMetaWordIdx = kTailPushDataUint4 * 4u + kPushSFWordsPerLane;
                    const float weight = __uint_as_float(ptx::exchange(w_tail[kMetaWordIdx], src_token_topk_idx % kNumTopk));
                    if constexpr (kUseXScales)
                        pulled_x_scale = __uint_as_float(ptx::exchange(w_tail[kMetaWordIdx], kNumTopk));

                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        *buffer.l1_topk_weights_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = weight;
                        if constexpr (kUseXScales)
                            *buffer.l1_x_scales_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = pulled_x_scale;
                        *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                            {current_rank_in_expert_idx, src_token_idx, src_topk_idx};
                        ptx::red_add_rel(
                            workspace.get_l1_full_count_ptr(ring_block_idx), num_l1_full_arrivals);
                    }
                    __syncwarp();
                    continue;
                }
            }

            if constexpr (kBatchedPull) {
                if (lane_idx == num_pending_pulls) {
                    stored_rank_idx = current_rank_in_expert_idx;
                    stored_src_token_topk_idx = src_token_topk_idx;
                    stored_src_topk_idx = src_topk_idx;
                    stored_pool_token_idx = pool_token_idx;
                    stored_num_l1_full_arrivals = num_l1_full_arrivals;
                }
                __syncwarp();
                if (++ num_pending_pulls == kNumPullTokens)
                    flush_batched_pulls();
                continue;
            }

            // The previous consumer must release all N tiles before we overwrite the slot.
            const auto wait_for_slot = [&]() {
                constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
                if constexpr (not kRingCoversFullPool) {
                    const auto l1_empty_count_target = get_ring_wave_idx(pool_block_idx) * kNumL1BlockNs;
                    if (l1_empty_count_target > 0) {
                        const auto empty_ptr = workspace.get_l1_empty_count_ptr(get_ring_block_idx(pool_block_idx));
                        while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);

                        // The SIMT pull overwrites with generic stores a slot the previous wave read by TMA (async proxy)
                        if constexpr (kUseSimtPull)
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                }
            };
            if (not direct)
                wait_for_slot();

            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
            if constexpr (kUseSimtPull) {
                // SIMT pull: each lane loads its 16-byte slices of the token into registers, then stores them, with no
                // SMEM bounce buffer and no TMA round trip. All remote loads of the token (data, SF, top-k weight and
                // x_scale) are issued before any local store, so they share one remote round trip
                DG_STATIC_ASSERT(kNumHiddenTokenBytes % (16 * 32) == 0, "Invalid hidden for the SIMT pull");
                constexpr uint32_t kNumPullUint4PerLane = kNumHiddenTokenBytes / (16 * 32 * kWarpsPerPull);
                constexpr uint32_t kNumSFUint32 = kHidden / kSFChunkK / kWarpsPerPull;
                constexpr uint32_t kNumSFUint32PerLane = math::constexpr_ceil_div(kNumSFUint32, 32u);
                DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % kSFChunkK == 0, "Invalid SF");
                const uint32_t data_offset = pull_part * kNumPullUint4PerLane * 32 + lane_idx;
                const uint32_t sf_offset = pull_part * kNumSFUint32;
                const auto remote_sf_ptr = sym_buffer.map(
                    buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                    current_rank_in_expert_idx);
                uint4 pulled[kNumPullUint4PerLane];
                #pragma unroll
                for (uint32_t j = 0; j < kNumPullUint4PerLane; ++ j) {
                    const auto ptr = reinterpret_cast<const uint4*>(src_base_ptr) + data_offset + j * 32;
                    pulled[j] = (kUseLowLatencyPath or kWidePull) ? __ldcg(ptr) : __ldcs(ptr);
                }
                uint32_t pulled_sf[kNumSFUint32PerLane];
                #pragma unroll
                for (uint32_t i = 0; i < kNumSFUint32PerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    pulled_sf[i] = j < kNumSFUint32 ? remote_sf_ptr[sf_offset + j] : 0;
                }
                float weight = 0.0f;
                if (pull_part == 0) {
                    if constexpr (not kUsePowLU)
                        weight = *sym_buffer.map(buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                                                 current_rank_in_expert_idx);
                    if constexpr (kUseXScales)
                        pulled_x_scale = *sym_buffer.map(
                            buffer.input_x_scales_buffer.get_base_ptr<float>() + src_token_idx, current_rank_in_expert_idx);
                }

                if (direct) {
                    // Pack the direct rows of each nonempty source before the
                    // overflow rows. Each warp must visit ring slots in pool
                    // order so it never waits on a row it still has to write.
                    if (token_idx < kDirectSlots) {
                        uint64_t previous = 0;
                        if (lane_idx < source) {
                            const auto ptr = workspace.get_expert_recv_count_ptr(lane_idx, phys_expert_idx);
                            while (((previous = ptx::ld_volatile(ptr)) >> 32) == 0);
                        }
                        token_idx_in_expert = count_direct_rows(static_cast<uint32_t>(previous)) + direct_row;
                    } else {
                        token_idx_in_expert = first_rows + (token_idx - kDirectSlots);
                    }
                    if (token_idx < kDirectSlots + stride) {
                        if constexpr (kLeadPull) {
                            // Earlier counts give the pool offset and this
                            // expert's count determines the padding credit.
                            if (lane_idx <= current_expert_idx) {
                                const auto ptr = workspace.get_expert_recv_count_sum_ptr(lane_idx);
                                uint64_t value;
                                do {
                                    value = ptx::ld_volatile(ptr);
                                } while ((value >> 32) != kNumRanks);
                                scheduler.stored_num_tokens_per_expert[0] = static_cast<uint32_t>(value);
                            }
                            __syncwarp();
                        } else {
                            scheduler.fetch_expert_recv_count();
                        }
                        expert_pool_block_offset = scheduler.get_pool_block_offset(current_expert_idx);
                    }
                    locate_row();
                    wait_for_slot();
                }
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).get_base_ptr();
                // Store SF and the token locally
                const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
                const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
                const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                    transform_sf_token_idx(token_idx_in_block);
                #pragma unroll
                for (uint32_t i = 0; i < kNumSFUint32PerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    if (j < kNumSFUint32)
                        __stcg(local_sf_ptr + static_cast<uint64_t>(sf_offset + j) * kNumSFRingTokens + sf_ring_token_idx, pulled_sf[i]);
                }
                #pragma unroll
                for (uint32_t j = 0; j < kNumPullUint4PerLane; ++ j)
                    reinterpret_cast<uint4*>(dst_base_ptr)[data_offset + j * 32] = pulled[j];

                // The token and SF are read by TMA (async proxy) in other CTAs: each lane orders its own stores before
                // the async proxy, and the warp barrier orders every lane's stores before the elected lane's release
                asm volatile("fence.proxy.async.global;" ::: "memory");
                __syncwarp();

                // Only the first warp owns the metadata. Each warp publishes its
                // part independently, including the padding credit on the last row.
                if (cute::elect_one_sync()) {
                    if (pull_part == 0) {
                        if constexpr (not kUsePowLU)
                            *buffer.l1_topk_weights_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = weight;
                        if constexpr (kUseXScales) {
                            *buffer.l1_x_scales_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = pulled_x_scale;
                        }

                        // Write source metadata for combine write-back (logical pool token)
                        *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                            {current_rank_in_expert_idx, src_token_idx, src_topk_idx};
                    }
                    ptx::red_add_rel(
                        workspace.get_l1_full_count_ptr(get_ring_block_idx(pool_block_idx)), num_l1_full_arrivals);
                }
                __syncwarp();
                continue;
            }
            const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).get_base_ptr();
            const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull),
                    pull_buffer.get_base_ptr(), kNumBytesPerPull
                );
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if constexpr (kUseFullPoolFP8FP4Path) {
                DG_STATIC_ASSERT(kNumHiddenTokenBytes <= kNumBytesPerPull,
                                 "Full-pool dispatch pull exceeds per-warp shared memory buffer");
                if (cute::elect_one_sync()) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(), src_base_ptr, pull_mbarrier, kNumHiddenTokenBytes);
                }
            } else {
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumChunks; ++ i) {
                        ptx::tma_load_1d(
                            pull_buffer.get_base_ptr(),
                            math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                            pull_mbarrier, kNumBytesPerPull
                        );
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                        i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                    }
                }
            }
            __syncwarp();

            // Load weight and x_scale before the SF copy to overlap the remote reads.
            const auto weight = kUsePowLU ? 0.0f : *sym_buffer.map(
                buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                current_rank_in_expert_idx);
            if constexpr (kUseXScales) {
                pulled_x_scale = *sym_buffer.map(
                    buffer.input_x_scales_buffer.get_base_ptr<float>() + src_token_idx, current_rank_in_expert_idx);
            }

            // Load and store SF (overlaps with last chunk's TMA load from remote)
            constexpr uint32_t kNumSFUint32 = kHidden / kSFChunkK;
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % kSFChunkK == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                current_rank_in_expert_idx);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            // A store waits for its own load, so a load-store loop spends one remote round trip per 32 SF words.
            // Issue every load first, so that they share one round trip with the weight and x_scale
            constexpr uint32_t kNumSFUint32PerLane = math::constexpr_ceil_div(kNumSFUint32, 32u);
            uint32_t pulled_sf[kNumSFUint32PerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumSFUint32PerLane; ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                pulled_sf[i] = j < kNumSFUint32 ? remote_sf_ptr[j] : 0;
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumSFUint32PerLane; ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    __stcg(local_sf_ptr + static_cast<uint64_t>(j) * kNumSFRingTokens + sf_ring_token_idx, pulled_sf[i]);
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync()) {
                if constexpr (not kUsePowLU)
                    *buffer.l1_topk_weights_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = weight;

                if constexpr (kUseXScales) {
                    *buffer.l1_x_scales_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = pulled_x_scale;
                }

                if constexpr (kUseFullPoolFP8FP4Path) {
                    // Wait for the one-shot TMA token load to complete
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumHiddenTokenBytes);
                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

                    // Store token to local L1 buffer via TMA
                    ptx::tma_store_1d(
                        dst_base_ptr, pull_buffer.get_base_ptr(), kNumHiddenTokenBytes);

                    // Write source metadata for combine write-back (logical pool token)
                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                    ptx::red_add_rel(
                        workspace.get_l1_full_count_ptr(get_ring_block_idx(pool_block_idx)), num_l1_full_arrivals);
                } else {
                    // Write source metadata for combine write-back (logical pool token)
                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                    // Complete last chunk's store
                    issue_and_wait_pull_store(kNumChunks - 1);
                    uint32_t ready_ring_block_idx = get_ring_block_idx(pool_block_idx);
                    if constexpr (kIsNVFP4 and not kRingCoversFullPool and kIntermediateHidden > 4096 and not kUseXScales) {
                        // Keep the ready-counter address local to this release. Reusing the
                        // empty-counter base across remote pulls spills dispatch registers.
                        asm volatile("mov.b32 %0, %1;" : "=r"(ready_ring_block_idx) : "r"(ready_ring_block_idx));
                    }
                    ptx::red_add_rel(
                        workspace.get_l1_full_count_ptr(ready_ring_block_idx), num_l1_full_arrivals);
                }
            }
            __syncwarp();
        }
        if constexpr (kBatchedPull) {
            if (num_pending_pulls > 0)
                flush_batched_pulls();
        }

        if constexpr (kPullMode == MegaMoEPullMode::DirectPerExpert) {
            // Cleanup needs every count even if this CTA had no input rows.
            if (sm_idx == 0)
                scheduler.fetch_expert_recv_count();
        }

        // Every CTA hands off its FC2 stores to dispatch. Decode epilogues can
        // start polling individual slots as soon as they arrive at this barrier.
        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        constexpr bool kNonBlockingSharedSentinel =
            kSharedSentinel and kCombineMode == MegaMoECombineMode::Sentinel and not kUseLowLatencyPath;
        const bool notify_peer = (kUseLowLatencyPath or kNonBlockingSharedSentinel) and needs_combine_signal(thread_idx);
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        if constexpr (kNonBlockingSharedSentinel) {
            // Epilogue warps already poll sentinel rows: only cleanup and peers on ordinary combine need the grid sync
            comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(workspace, sm_idx, thread_idx, []() {});
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            if (notify_peer)
                signal_peer(thread_idx);
        }
        if constexpr (kUseLowLatencyPath) {
            // CTA 0 resets the scheduler and ring. Use a few more CTAs to clear
            // source indices, with 4 lanes per (expert, rank) instead of a warp.
            if (sm_idx <= kCleanCTAs) {
                // The local barrier above covers the producers. Only dispatch needs the acquire below.
                comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(workspace, sm_idx, thread_idx, []() {});
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            } else if (thread_idx == 0) {
                ptx::red_add_rel(workspace.get_grid_sync_count_ptr<kEpilogueGridSyncIndex>(), 1u);
            }
            if (notify_peer)
                signal_peer(thread_idx);

            if (sm_idx == 0) {
                if (thread_idx < kNumDeviceLocalityDomains) {
                    workspace.get_l1_task_count_ptr()[thread_idx] = 0;
                    workspace.get_l2_task_count_ptr()[thread_idx] = 0;
                    workspace.get_sched_cluster_count_ptr()[thread_idx] = 0;
                }
                for (uint32_t i = thread_idx; i < kNumExpertsPerRank; i += kNumDispatchThreads)
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                // Decode counts are in physical order and SM 0 always participates in pull.
                if (warp_idx == 0 and cumulative_local_expert_recv_stats != nullptr) {
                    #pragma unroll
                    for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumExpertsPerRank, 32u); ++ i) {
                        const uint32_t expert = i * 32 + lane_idx;
                        if (expert < kNumExpertsPerRank)
                            ptx::red_add(cumulative_local_expert_recv_stats + expert,
                                         static_cast<int>(scheduler.stored_num_tokens_per_expert[i]));
                    }
                }
                const auto blocks = scheduler.get_num_total_pool_blocks();
                for (uint32_t i = thread_idx; i < blocks and i < kNumRingBlocks; i += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr(i) = 0;
                    *workspace.get_l1_empty_count_ptr(i) = 0;
                    *workspace.get_l2_full_mask_ptr(i) = 0;
                    *workspace.get_l2_empty_count_ptr(i) = 0;
                }
            } else if (sm_idx <= kCleanCTAs) {
                constexpr uint32_t kLaneMask = 0xffffffffu >> (32 - kLanesPerPair);
                const uint32_t group_mask = kLaneMask << (lane_idx / kLanesPerPair * kLanesPerPair);
                for (uint32_t i = (sm_idx - 1) * kPairsPerCTA + thread_idx / kLanesPerPair;
                     i < kNumExperts; i += kCleanCTAs * kPairsPerCTA) {
                    const auto rank = i % kNumRanks, expert = i / kNumRanks;
                    const auto ptr = workspace.get_expert_recv_count_ptr(rank, expert);
                    uint64_t count;
                    while (((count = ptx::ld_volatile(ptr)) >> 32) == 0);
                    // Indices carried by the count never touched the source array.
                    if ((count >> 34) == 0) {
                        for (uint32_t j = lane_idx % kLanesPerPair; j < static_cast<uint32_t>(count); j += kLanesPerPair)
                            *workspace.get_src_token_topk_idx_ptr(expert, rank, j) = 0;
                    }
                    __syncwarp(group_mask);
                    if (lane_idx % kLanesPerPair == 0)
                        *ptr = 0;
                }
            }
            if constexpr (kShareCombine) {
                if (sm_idx > kCleanCTAs)
                    combine_stripes(kEpilogueWorkers + warp_idx * kHelperCTAs + sm_idx - kCleanCTAs - 1);
            }
        } else if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumDeviceLocalityDomains; ++ i) {
                    workspace.get_l1_task_count_ptr()[i] = workspace.get_l2_task_count_ptr()[i] = 0;
                    workspace.get_shared_l1_task_count_ptr()[i] = workspace.get_shared_l2_task_count_ptr()[i] = 0;
                    workspace.get_sched_cluster_count_ptr()[i] = 0;
                }
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else {
            // Other SMs: clean blocks (walk LPT-sorted slots -> physical expert IDs)
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const uint32_t phys_expert_idx = scheduler.get_expert_id(i);
                const auto num_recv_tokens = scheduler.get_num_tokens(i);
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    if (cute::elect_one_sync())
                        *workspace.get_expert_recv_count_sum_ptr(phys_expert_idx) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + phys_expert_idx, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
            // Clear used source slots, pushed token packets, and per-rank counts across all non-zero SMs' dispatch warps
            for (uint32_t pair_idx = (sm_idx - 1) * kNumDispatchWarps + warp_idx;
                 pair_idx < kNumExperts; pair_idx += (kNumSMs - 1) * kNumDispatchWarps) {
                const uint32_t local_expert_idx = pair_idx / kNumRanks;
                const uint32_t src_rank_idx = pair_idx % kNumRanks;
                const auto count_ptr = workspace.get_expert_recv_count_ptr(src_rank_idx, local_expert_idx);
                uint64_t count;
                while (((count = ptx::ld_volatile(count_ptr)) >> 32) == 0);
                uint32_t num_source_tokens = static_cast<uint32_t>(count);
                if constexpr ((kEarlyDispatch or kSharedSentinel) and kCanUseSentinel) {
                    if (((count & ~kPushRankBit) >> 34) != 0)
                        num_source_tokens = 0;
                }
                for (uint32_t k = lane_idx; k < num_source_tokens; k += 32)
                    *workspace.get_src_token_topk_idx_ptr(local_expert_idx, src_rank_idx, k) = 0;
                if constexpr (kCanPushTokens) {
                    // `pair_idx < kNumPushPairs <= kNumExperts` maps 1-to-1 to pushed `(token = local_expert_idx, src_rank_idx)`
                    // and reads `count` before `*count_ptr = 0`, avoiding any cross-CTA race on `expert_recv_count(..., 0)`.
                    if (pair_idx < kNumPushPairs and (count & kPushRankBit) != 0 and src_rank_idx != sym_buffer.rank_idx) {
                        auto* const slot = reinterpret_cast<uint4*>(
                            workspace.get_src_token_topk_idx_ptr(local_expert_idx, src_rank_idx, kPushWordBase));
                        uint32_t first_word = 0;
                        asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                                     : "=r"(first_word) : "l"(slot + lane_idx));
                        if (__any_sync(0xffffffff, first_word != 0)) {
                            #pragma unroll
                            for (uint32_t q = 0; q < kPushEncodedUint4PerLane; ++ q) {
                                asm volatile("st.relaxed.sys.global.v4.u32 [%0], {0, 0, 0, 0};"
                                             :: "l"(slot + q * 32 + lane_idx) : "memory");
                            }
                        }
                    }
                }
                __syncwarp();
                if (lane_idx == 0)
                    *count_ptr = 0;
                __syncwarp();
            }
        }

        // Wait for all ranks to finish cleaning (or flip device-side 2-parity and exit immediately)
        if constexpr (kDropTrailingBarrier) {
            if (sm_idx == 0 and thread_idx == 0)
                workspace.signals->dispatch_parity ^= 1u;
        } else {
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                 kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                /* All SMs must finish cleaning before SM 0 signals */ true,
                /* At the end of kernel does not need to sync */ false
            );
        }
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        auto advance_act_pipeline = [&](uint32_t& k_block_idx) {
            ++ k_block_idx;
            stage_idx = stage_idx == kNumActStages - 1 ? 0 : stage_idx + 1;
            phase ^= stage_idx == 0;
        };
        const auto act_full_barrier = [&](const uint32_t& idx) -> Barrier& {
            if constexpr (kSplitRings) return shared_storage.act_ring.full[idx];
            else return shared_storage.full_barriers[idx];
        };
        [[maybe_unused]] bool first_task = true;
        for_each_tma_task([&](const task_info_t& task_info, sched::BlockPhase block_phase, uint32_t shape_k, uint32_t /*shape_n*/) {
            auto tensor_map_a_ptr = block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                    block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                    block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                  /*block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            // Routed blocks load only their valid (UMMA-aligned) rows
            // NOTES: shared blocks keep full-row loads; add their maps if shared experts show up in decode
            const uint32_t num_tma_rows = task_info.get_umma_aligned_valid_m() / 2;
            const bool is_partial_load = not task_info.is_shared() and num_tma_rows < LOAD_BLOCK_M;
            if (is_partial_load) {
                tensor_map_a_ptr = &partial_act_maps.maps[static_cast<uint32_t>(block_phase) - 1]
                    [num_tma_rows / layout::MegaMoEPartialActMaps::kRowStep - 1];
            }
            const auto tensor_map_sfa_ptr = block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const bool is_split_k = kSplitSharedK and task_info.is_shared();
            const auto num_k_blocks = math::ceil_div(shape_k, is_split_k ? SHARED_BLOCK_K : BLOCK_K);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (block_phase == sched::BlockPhase::Linear1) {
                // The first activation tile waits on remote rows. Use that
                // time to warm the same columns of a later FC1 weight tile.
                if constexpr (kFC1Prefetch == MegaMoEFC1Prefetch::TailAndAhead) {
                    if (first_task and cute::elect_one_sync()) {
                        constexpr uint32_t kTilesN = L1_SHAPE_N / BLOCK_N;
                        const auto tile = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
                        constexpr uint32_t kAhead = BLOCK_M == 96 ? 8 : 7;
                        constexpr uint32_t kSlices = BLOCK_M == 96 ? 4 : 8;
                        prefetch_fc1((task_info.local_expert_idx + kAhead) * kTilesN + tile, 0, kSlices);
                    }
                    first_task = false;
                }
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto expected_arrivals = kWarpsPerPull * BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != expected_arrivals);
                asm volatile("fence.proxy.async.global;" ::: "memory");
            } else if (block_phase == sched::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }

            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            // Issue activation loads in pairs on decode. Each stage still waits
            // on its own FC1 dependency and on the consumer's empty barrier.
            #pragma unroll (kUseLowLatencyPath ? 2 : 1)
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_act_pipeline(k_block_idx)) {
                if (block_phase == sched::BlockPhase::Linear2) {
                    l2_k_block_dependency.wait(k_block_idx);
                    // Blockwise-128 reuses one SF word across `kNumSFStagesPerLoad` K blocks, but its later
                    // bytes are produced by those blocks' L1 epilogue: wait for all of them or they are stale.
                    if constexpr (kNumSFStagesPerLoad > 1) {
                        if ((k_block_idx % kNumSFStagesPerLoad) == 0) {
                            #pragma unroll
                            for (uint32_t j = 1; j < kNumSFStagesPerLoad; ++ j) {
                                if (k_block_idx + j < num_k_blocks)
                                    l2_k_block_dependency.wait(k_block_idx + j);
                            }
                        }
                    }
                }

                // Wait consumer release
                if constexpr (kSplitRings)
                    shared_storage.act_ring.empty[stage_idx].wait(phase ^ 1);
                else
                    shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                // NOTES: split shared K blocks only exist with FP8 activations, so their K bytes equal elements
                uint32_t m_idx = block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * (is_split_k ? SHARED_BLOCK_K : BLOCK_K_BYTES);
                const uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
                // Blockwise-128 reuses one SF word per `kNumSFStagesPerLoad` K blocks, so only the first loads SFA
                const bool load_sfa = (k_block_idx % kNumSFStagesPerLoad) == 0;
                uint32_t sfa_k_idx = is_split_k ? k_idx / kSFChunkK :
                    (k_block_idx / kNumSFStagesPerLoad) * kNumSFWordsPerStage;

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync()) {
                    if (is_split_k) {
                        tma::copy<SHARED_BLOCK_K, LOAD_BLOCK_M, kSwizzleK64Mode, a_dtype_t, false, kActsCacheHint>(
                            tensor_map_a_ptr, &act_full_barrier(stage_idx), shared_storage.smem_a[stage_idx], k_idx, m_idx, 2);
                    } else {
                        tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t, false, kActsCacheHint>(
                            tensor_map_a_ptr, &act_full_barrier(stage_idx), shared_storage.smem_a[stage_idx], k_idx, m_idx, 2);
                    }
                    if (load_sfa) {
                        tma::copy<SF_BLOCK_M, 1, 0>(
                            tensor_map_sfa_ptr, &act_full_barrier(stage_idx), shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    }
                    if (is_leader_cta) {
                        const uint32_t num_a_bytes = is_split_k ? LOAD_BLOCK_M * SHARED_BLOCK_K :
                                                     is_partial_load ? num_tma_rows * BLOCK_K_BYTES * static_cast<uint32_t>(sizeof(a_dtype_t)) :
                                                     sizeof(SharedStorage::smem_a[0]);
                        act_full_barrier(stage_idx).arrive_and_expect_tx(
                            num_a_bytes * 2 + (load_sfa ? sizeof(SharedStorage::smem_sfa[0]) * 2 : 0));
                    } else {
                        act_full_barrier(stage_idx).arrive(0u);
                    }
                }
                __syncwarp();
            }
        });
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        for_each_tma_task([&](const task_info_t& task_info, sched::BlockPhase block_phase, uint32_t shape_k, uint32_t shape_n) {
            const auto tensor_map_b_ptr = block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                          block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights :
                                          block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights :
                                        /*block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
            const auto tensor_map_sfb_ptr = block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                            block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf :
                                            block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf :
                                          /*block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

            const auto shape_sfb_k = math::ceil_div(shape_k, kSFChunkK);
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const bool is_split_k = kSplitSharedK and task_info.is_shared();
            const auto num_k_blocks = math::ceil_div(shape_k, is_split_k ? SHARED_BLOCK_K : BLOCK_K);

            const uint32_t half_n = shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
            const uint32_t half_n_idx = n_idx - half_idx * half_n, expert_idx = task_info.is_shared() ? 0 : task_info.local_expert_idx;
            constexpr uint64_t kWeightEvictLast = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_LAST);
            constexpr uint64_t kWeightEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
            const bool reuse_weights_in_l2 = not task_info.is_shared() and task_info.num_m_blocks >= 2;
            const uint64_t weight_cache_hint = reuse_weights_in_l2 ? kWeightEvictLast : kWeightEvictFirst;

            #pragma unroll 1
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset
                // NOTES: TMA coordinates of packed FP4 weights are in elements, as for the unpacked ones
                uint32_t k_idx = k_block_idx * (is_split_k ? SHARED_BLOCK_K : BLOCK_K_BYTES);
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = task_info.is_shared() ?
                    (is_split_k ? k_idx / kSFChunkK : (k_block_idx / kNumSFStagesPerLoad) * kNumSFWordsPerStage) :
                    task_info.local_expert_idx * shape_sfb_k + (k_block_idx / kNumSFStagesPerLoad) * kNumSFWordsPerStage;

                // TMA copy weights with SF
                if constexpr (kUseShuffledWeights) {
                    // TRT weights are 2D `[E * N, K]` rows (no shared experts); `localize_rows` homes row half `d` of each expert in domain `d`
                    const uint32_t expert_n_idx = task_info.local_expert_idx * shape_n + n_idx;

                    // Rows land in GMEM order; L1's row swap and L2's 32-row shuffle are undone in the epilogue
                    if (cute::elect_one_sync()) {
                        if (reuse_weights_in_l2) {
                            tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, false, kWeightEvictLast>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], k_idx, expert_n_idx, 2);
                        } else {
                            tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, false, kWeightEvictFirst>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], k_idx, expert_n_idx, 2);
                        }
                    }
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
                        const uint32_t sf_row_block = expert_n_idx / 128;
                        const uint32_t sf_k_chunk = k_block_idx * kNumSFWordsPerStage;
                        cute::SM100_TMA_2SM_LOAD_3D::copy(
                            tensor_map_sfb_ptr, full, weight_cache_hint, shared_storage.smem_sfb[stage_idx],
                            0, sf_k_chunk, sf_row_block);
                        if (is_leader_cta)
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                (sizeof(SharedStorage::smem_b[0]) + sizeof(SharedStorage::smem_sfb[0])) * 2);
                        else
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                } else if constexpr (kUseInterleavedWeights) {
                    // Gate/up interleaved weights: L1 rows reordered into the `megamoe` SMEM order by the
                    // descriptor; L2 rows are plain. SFs are CUTLASS 128x4 atoms (TRT SMEM order).
                    const uint32_t expert_n_idx = task_info.local_expert_idx * shape_n + n_idx;
                    const bool is_l1 = block_phase == sched::BlockPhase::Linear1;
                    auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
                    if (is_l1) {
                        #pragma unroll
                        for (uint32_t atom = 0; atom < BLOCK_K_BYTES / 128; ++ atom) {
                            auto* tile = shared_storage.smem_b[stage_idx] + atom * LOAD_BLOCK_N * 128;
                            if (cute::elect_one_sync()) {
                                if constexpr (kIsWeightFP8 and not kUseUpGateBlock16) {
                                    cute::SM100_TMA_2SM_LOAD_4D::copy(
                                        tensor_map_b_ptr, full, weight_cache_hint, tile,
                                        k_idx + atom * 128, 0, 0, expert_n_idx / 16);
                                } else {
                                    cute::SM100_TMA_2SM_LOAD_5D::copy(
                                        tensor_map_b_ptr, full, weight_cache_hint, tile,
                                        k_idx + atom * 128, 0, 0, 0, expert_n_idx / 32);
                                }
                            }
                        }
                    } else if (cute::elect_one_sync()) {
                        if (reuse_weights_in_l2) {
                            tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4, kWeightEvictLast>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                        } else {
                            tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4, kWeightEvictFirst>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                        }
                    }
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        const uint32_t sf_row_block = expert_n_idx / 128;
                        const uint32_t sf_k_chunk = k_block_idx * kNumSFWordsPerStage;
                        if (is_l1) {
                            #pragma unroll
                            for (uint32_t i = 0; i < BLOCK_N / 128; ++ i)
                                cute::SM100_TMA_2SM_LOAD_5D::copy(
                                    tensor_map_sfb_ptr, full, weight_cache_hint,
                                    shared_storage.smem_sfb[stage_idx] + i * kNumSFWordsPerStage * kNumUTCCPAlignedElems,
                                    0, 0, 0, 0, (sf_row_block + i) * shape_sfb_k + sf_k_chunk);
                        } else {
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                tensor_map_sfb_ptr, full, weight_cache_hint, shared_storage.smem_sfb[stage_idx],
                                0, sf_k_chunk, sf_row_block);
                        }
                        if (is_leader_cta)
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                (sizeof(SharedStorage::smem_b[0]) + sizeof(SharedStorage::smem_sfb[0])) * 2);
                        else
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                } else if (cute::elect_one_sync()) {
                    // Blockwise-128 reuses one SF word per `kNumSFStagesPerLoad` K blocks, so only the first loads SFB
                    const bool load_sfb = (k_block_idx % kNumSFStagesPerLoad) == 0;
                    if (is_split_k) {
                        tma::copy_nd<SHARED_BLOCK_K, LOAD_BLOCK_N, kSwizzleK64Mode, shared_b_dtype_t, 4>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 2, k_idx, half_n_idx, half_idx, expert_idx);
                        if (load_sfb) {
                            tma::copy<BLOCK_N, 1, 0>(
                                tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        }
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                LOAD_BLOCK_N * SHARED_BLOCK_K * 2 + (load_sfb ? sizeof(SharedStorage::smem_sfb[0]) * 2 : 0));
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else if (task_info.is_shared()) {
                        bool loaded_concat = false;
                        if constexpr (kUseConcatWeights) {
                            if (task_info.block_phase == sched::BlockPhase::SharedLinear1) {
                                tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t, 5>(
                                    tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 2, k_idx, 0u, 0u, n_idx / 16, 0u);
                                loaded_concat = true;
                            }
                        }
                        if (not loaded_concat) {
                            tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t, 4>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 2, k_idx, half_n_idx, half_idx, expert_idx);
                        }
                        if (load_sfb) {
                            tma::copy<BLOCK_N, 1, 0>(
                                tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        }
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                sizeof(SharedStorage::smem_b[0]) * 2 + (load_sfb ? sizeof(SharedStorage::smem_sfb[0]) * 2 : 0));
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else {
                        if constexpr (kStageBothScales) {
                            // Issue SFB before the packed weights. Both loads use the same reuse hint.
                            auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
                            cute::SM100_TMA_2SM_LOAD_2D::copy(
                                tensor_map_sfb_ptr, full, weight_cache_hint, shared_storage.smem_sfb[stage_idx],
                                sfb_n_idx, sfb_k_idx);
                            cute::SM100_TMA_2SM_LOAD_4D::copy(
                                tensor_map_b_ptr, full, weight_cache_hint, shared_storage.smem_b[stage_idx],
                                k_idx, half_n_idx, half_idx, expert_idx);
                        } else if constexpr (kPackedFP4Weights) {
                            if (reuse_weights_in_l2) {
                                tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kPackedWeightSwizzle, cutlass::float_e2m1_t, 4, kWeightEvictLast>(
                                    tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<cutlass::float_e2m1_t*>(shared_storage.smem_b[stage_idx]), 2, k_idx, half_n_idx, half_idx, expert_idx);
                            } else {
                                tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kPackedWeightSwizzle, cutlass::float_e2m1_t, 4, kWeightEvictFirst>(
                                    tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<cutlass::float_e2m1_t*>(shared_storage.smem_b[stage_idx]), 2, k_idx, half_n_idx, half_idx, expert_idx);
                            }
                        } else {
                            bool loaded_concat = false;
                            if constexpr (kUseConcatWeights) {
                                if (task_info.block_phase == sched::BlockPhase::Linear1) {
                                    if (reuse_weights_in_l2) {
                                        tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 5, kWeightEvictLast>(
                                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, 0u, 0u, n_idx / 16, expert_idx);
                                    } else {
                                        tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 5, kWeightEvictFirst>(
                                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, 0u, 0u, n_idx / 16, expert_idx);
                                    }
                                    loaded_concat = true;
                                }
                            }
                            if (not loaded_concat) {
                                if (reuse_weights_in_l2) {
                                    tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4, kWeightEvictLast>(
                                        tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                                } else {
                                    tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4, kWeightEvictFirst>(
                                        tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                                }
                            }
                        }
                        if (load_sfb and not kStageBothScales) {
                            if (reuse_weights_in_l2) {
                                tma::copy<BLOCK_N, 1, 0, uint32_t, false, kWeightEvictLast>(
                                    tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                            } else {
                                tma::copy<BLOCK_N, 1, 0, uint32_t, false, kWeightEvictFirst>(
                                    tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                            }
                        }
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                sizeof(SharedStorage::smem_b[0]) * kNumRoutedBTxTiles +
                                (load_sfb ? sizeof(SharedStorage::smem_sfb[0]) * 2 : 0));
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        });
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            // Make instruction descriptor with block scaling
            // NOTES: always swap A/B
            auto routed_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                    mma_b_fmt_t, mma_a_fmt_t, float, sf_fmt_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            auto shared_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                mma_shared_b_fmt_t, mma_a_fmt_t, float, sf_fmt_t,
                UMMA_M, UMMA_N,
                cute::UMMA::Major::K, cute::UMMA::Major::K
            >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);
            // SF descriptors differ only in the start address (`lo`, 16-byte units): build the bases once and
            // advance them by stage and word offsets instead of rebuilding each descriptor from a pointer
            const uint32_t sfa_desc_lo = mma::sm100::make_sf_desc(shared_storage.smem_sfa[0]).lo;
            const uint32_t sfb_desc_lo = mma::sm100::make_sf_desc(shared_storage.smem_sfb[0]).lo;
            auto sfa_lo = [&](const uint32_t stg, const uint32_t word_off) {
                return sfa_desc_lo + stg * (sizeof(SharedStorage::smem_sfa[0]) >> 4u) + word_off / 4u;
            };
            auto sfb_lo = [&](const uint32_t stg, const uint32_t word_off) {
                return sfb_desc_lo + stg * (sizeof(SharedStorage::smem_sfb[0]) >> 4u) + word_off / 4u;
            };

            DG_STATIC_ASSERT(sizeof(weight_dtype_t) == sizeof(shared_b_dtype_t), "Weight SMEM descriptors must use identical addressing");
            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, UMMA_BLOCK_K_BYTES, kSwizzleAMode>(shared_storage.smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, UMMA_BLOCK_K_BYTES, kSwizzleBMode>(shared_storage.smem_b[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo;
            const uint32_t b_desc_lo = b_desc.lo;
            auto a_desc_k96 = a_desc;
            auto b_desc_k96 = b_desc;
            a_desc_k96.lbo_mode_ = 1u;
            b_desc_k96.lbo_mode_ = 1u;

            // The K=64 MMA reads a packed B row per stage. Only the smaller tile supports split shared experts.
            auto k64_a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleK64Mode, kSwizzleK64Mode>(shared_storage.smem_a[0], 0, 0);
            auto k64_b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, kPackedWeightSwizzle, kPackedWeightSwizzle>(shared_storage.smem_b[0], 0, 0);
            const uint32_t k64_a_desc_lo = k64_a_desc.lo;
            const uint32_t k64_b_desc_lo = k64_b_desc.lo;
            if constexpr (kPackedFP4Weights) {
                // Bit 31 (`k_size_`) selects the K=64 dense `kind::mxf8f6f4` MMA on SM107
                routed_instr_desc.k_size_ = 1;
                shared_instr_desc.k_size_ = 1;
            }

            // Checks for MMA instructions
            DG_STATIC_ASSERT((UMMA_M == 64  and UMMA_N %  8 == 0 and  8 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            // SF slot indices, kept in `[0, num_slots)` so taking a slot needs no modulo
            [[maybe_unused]] uint32_t sf_slot_counter = 0;
            [[maybe_unused]] uint32_t sf_ring_slot_counter = 0;
            [[maybe_unused]] auto take_slot = [](uint32_t& counter, const uint32_t& num_slots) {
                const uint32_t slot = counter;
                counter = (slot + 1u == num_slots) ? 0u : slot + 1u;
                return slot;
            };
            task_info_t task_info;
            while (scheduler.get_next_task(task_info)) {
                const bool is_split_k = kSplitSharedK and task_info.is_shared();
                const auto num_k_blocks = task_info.shape_k / (is_split_k ? SHARED_BLOCK_K : BLOCK_K);
                const uint32_t umma_n = task_info.get_umma_aligned_valid_m();

                // Dynamic update of UMMA N based on effective M
                auto& instr_desc = task_info.is_shared() ? shared_instr_desc : routed_instr_desc;
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, umma_n);

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                // Empty barrier arrival
                auto empty_barrier_arrive_stage = [&](const uint32_t& stg, const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stg]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                uint32_t k_block_idx = 0;
                if constexpr (kMainloop == MegaMoEMainloop::SM103UltraK96) {
                    // SM103 Ultra K=96 mainloop: 3 BLOCK_K=256 stages (768 FP4) -> 8 K=96 MMAs (1.5x TC peak).
                    // Any remainder stages (`num_k_blocks % 3 != 0`) fall through to the `Default` loop below.
                    auto instr_desc_k96 = instr_desc;
                    instr_desc_k96.k_size_ = 1u;
                    const uint32_t sfa_chunk_stride = (umma_n > 128u) ? 8u : 4u;

                    auto next_k96_slot = [&](uint32_t& slot_sfa, uint32_t& slot_sfb) {
                        const uint32_t slot = take_slot(sf_ring_slot_counter, kMainloopPlan.num_ring_slots);
                        slot_sfa = tmem_base + kTmemStartColOfSFA + slot * kMainloopPlan.cols_per_ring_slot;
                        slot_sfb = slot_sfa + 3u * kNumSFATmemCols;
                    };

                    auto utccp_sf_chunk = [&](const uint32_t stg, const uint32_t sf_chunk,
                                              const uint32_t slot_sfa_base, const uint32_t slot_sfb_base,
                                              const uint32_t chunk_in_pair) {
                        using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                        const uint32_t sfa_dst = slot_sfa_base + chunk_in_pair * sfa_chunk_stride;
                        const uint32_t sfb_dst = slot_sfb_base + chunk_in_pair * 4u;
                        #pragma unroll
                        for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                            if (i == 0u or i * kNumUTCCPAlignedElems < task_info.valid_m) {
                                sf_desc.lo = sfa_lo(stg, sf_chunk * SF_BLOCK_M + i * kNumUTCCPAlignedElems);
                                if (cute::elect_one_sync()) cute_utccp_t::copy(sf_desc, sfa_dst + i * 4u);
                            }
                        }
                        #pragma unroll
                        for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                            sf_desc.lo = sfb_lo(stg,
                                ((kUseShuffledWeights or kUseInterleavedWeights)
                                    ? i * (kNumSFWordsPerStage * kNumUTCCPAlignedElems) + sf_chunk * kNumUTCCPAlignedElems
                                    : sf_chunk * SF_BLOCK_N + i * kNumUTCCPAlignedElems));
                            if (cute::elect_one_sync()) cute_utccp_t::copy(sf_desc, sfb_dst + i * 4u);
                        }
                    };

                    // `lo` = current stage start (bits 0..15) | next stage start (bits 16..31, LBO mode 1);
                    // the K offset (< 8 units) never carries out of the start address field
                    auto k96_lo = [](const uint32_t cur, const uint32_t nxt) { return cur | (nxt << 16u); };
                    auto issue_k96_mma = [&](const uint32_t a_lo, const uint32_t b_lo,
                                             const uint32_t k_off_16b,
                                             const uint32_t sfa_col, const uint32_t sfb_col,
                                             const uint32_t sf_id, const bool acc) {
                        a_desc_k96.lo = a_lo + k_off_16b;
                        b_desc_k96.lo = b_lo + k_off_16b;
                        const uint64_t runtime_idesc =
                            mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc_k96, sf_id, sf_id);
                        if (cute::elect_one_sync()) ptx::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                            b_desc_k96, a_desc_k96, tmem_base + accum_stage_idx * UMMA_N,
                            acc, runtime_idesc, sfb_col, sfa_col);
                    };

                    for (; k_block_idx + 2u < num_k_blocks; k_block_idx += 3u) {
                        const uint32_t s0 = stage_idx, p0 = phase;
                        stage_idx = (stage_idx + 1u == kNumStages) ? 0u : (stage_idx + 1u);
                        phase ^= (stage_idx == 0u);
                        const uint32_t s1 = stage_idx, p1 = phase;
                        stage_idx = (stage_idx + 1u == kNumStages) ? 0u : (stage_idx + 1u);
                        phase ^= (stage_idx == 0u);
                        const uint32_t s2 = stage_idx, p2 = phase;
                        stage_idx = (stage_idx + 1u == kNumStages) ? 0u : (stage_idx + 1u);
                        phase ^= (stage_idx == 0u);

                        const uint32_t a0 = a_desc_lo + s0 * (sizeof(SharedStorage::smem_a[0]) >> 4u);
                        const uint32_t b0 = b_desc_lo + s0 * (sizeof(SharedStorage::smem_b[0]) >> 4u);
                        const uint32_t a1 = a_desc_lo + s1 * (sizeof(SharedStorage::smem_a[0]) >> 4u);
                        const uint32_t b1 = b_desc_lo + s1 * (sizeof(SharedStorage::smem_b[0]) >> 4u);
                        const uint32_t a2 = a_desc_lo + s2 * (sizeof(SharedStorage::smem_a[0]) >> 4u);
                        const uint32_t b2 = b_desc_lo + s2 * (sizeof(SharedStorage::smem_b[0]) >> 4u);
                        const uint32_t a00 = k96_lo(a0, a0), a01 = k96_lo(a0, a1), a11 = k96_lo(a1, a1), a12 = k96_lo(a1, a2), a22 = k96_lo(a2, a2);
                        const uint32_t b00 = k96_lo(b0, b0), b01 = k96_lo(b0, b1), b11 = k96_lo(b1, b1), b12 = k96_lo(b1, b2), b22 = k96_lo(b2, b2);

                        // The 4 SF ring slots of this group, taken in pair order by every lane ahead of the waits
                        uint32_t sfa_b, sfb_b, p1_sfa_b, p1_sfb_b, p2_sfa_b, p2_sfb_b, p3_sfa_b, p3_sfb_b;
                        next_k96_slot(sfa_b, sfb_b);
                        next_k96_slot(p1_sfa_b, p1_sfb_b);
                        next_k96_slot(p2_sfa_b, p2_sfb_b);
                        next_k96_slot(p3_sfa_b, p3_sfb_b);

                        // Pair 0 (K = 0..191): MMA 0 (s0+0B), MMA 1 (s0+48B)
                        shared_storage.full_barriers[s0].wait(p0);
                        ptx::tcgen05_after_thread_sync();
                        utccp_sf_chunk(s0, 0u, sfa_b, sfb_b, 0u);
                        utccp_sf_chunk(s0, 1u, sfa_b, sfb_b, 1u);
                        utccp_sf_chunk(s0, 2u, sfa_b, sfb_b, 2u);
                        issue_k96_mma(a00, b00, 0u, sfa_b, sfb_b, 0u, k_block_idx > 0u);
                        issue_k96_mma(a00, b00, 3u, sfa_b + sfa_chunk_stride, sfb_b + 4u, 2u, true);
                        __syncwarp();

                        // Pair 1 (K = 192..383): wait s1, MMA 2 (s0+96B -> s1+0B), release s0
                        shared_storage.full_barriers[s1].wait(p1);
                        ptx::tcgen05_after_thread_sync();
                        utccp_sf_chunk(s0, 3u, p1_sfa_b, p1_sfb_b, 0u);
                        utccp_sf_chunk(s1, 0u, p1_sfa_b, p1_sfb_b, 1u);
                        utccp_sf_chunk(s1, 1u, p1_sfa_b, p1_sfb_b, 2u);
                        issue_k96_mma(a01, b01, 6u, p1_sfa_b, p1_sfb_b, 0u, true);
                        __syncwarp();
                        empty_barrier_arrive_stage(s0, false);

                        // MMA 3 (s1+16B) + Pair 2 head: UTCCP (s1,2..3) & MMA 4 (s1+64B) before waiting on s2
                        issue_k96_mma(a11, b11, 1u, p1_sfa_b + sfa_chunk_stride, p1_sfb_b + 4u, 2u, true);
                        utccp_sf_chunk(s1, 2u, p2_sfa_b, p2_sfb_b, 0u);
                        utccp_sf_chunk(s1, 3u, p2_sfa_b, p2_sfb_b, 1u);
                        issue_k96_mma(a11, b11, 4u, p2_sfa_b, p2_sfb_b, 0u, true);
                        __syncwarp();

                        // Pair 2 tail (K = 480..575): wait s2, UTCCP (s2,0), MMA 5 (s1+112B -> s2+0B), release s1
                        shared_storage.full_barriers[s2].wait(p2);
                        ptx::tcgen05_after_thread_sync();
                        utccp_sf_chunk(s2, 0u, p2_sfa_b, p2_sfb_b, 2u);
                        issue_k96_mma(a12, b12, 7u, p2_sfa_b + sfa_chunk_stride, p2_sfb_b + 4u, 2u, true);
                        __syncwarp();
                        empty_barrier_arrive_stage(s1, false);

                        // Pair 3 (K = 576..767): UTCCP (s2,1..3), MMA 6 (s2+32B), MMA 7 (s2+80B), release s2
                        utccp_sf_chunk(s2, 1u, p3_sfa_b, p3_sfb_b, 0u);
                        utccp_sf_chunk(s2, 2u, p3_sfa_b, p3_sfb_b, 1u);
                        utccp_sf_chunk(s2, 3u, p3_sfa_b, p3_sfb_b, 2u);
                        issue_k96_mma(a22, b22, 2u, p3_sfa_b, p3_sfb_b, 0u, true);
                        issue_k96_mma(a22, b22, 5u, p3_sfa_b + sfa_chunk_stride, p3_sfb_b + 4u, 2u, true);
                        __syncwarp();
                        empty_barrier_arrive_stage(s2, k_block_idx + 2u == num_k_blocks - 1u);
                    }
                    // Start K=64 tail on the next unused K=96 SF slot to avoid WAR hazard with Pair 3
                    // `take_slot` does not wrap a counter that starts out of range: each ring slot must hold 3 base slots
                    DG_STATIC_ASSERT(kMainloopPlan.num_base_sf_slots == 3u * kMainloopPlan.num_ring_slots,
                                     "The K=64 tail maps each K=96 ring slot to 3 base SF slots");
                    sf_slot_counter = sf_ring_slot_counter * 3u;
                } else if constexpr (kMainloop == MegaMoEMainloop::SM107K128) {
                    // SM107 K=128 FP4 mainloop: 2 MMAs per BLOCK_K=256 stage (no cross-stage grouping, no `Default` tail).
                    // {k_size_upper_=bit3, k_size_lower_=bit31} = {1, 0} selects dense K=128.
                    auto instr_desc_k128 = instr_desc;
                    instr_desc_k128.desc_ = (instr_desc.desc_ & ~(1u << 31u)) | (1u << 3u);
                    const uint32_t sfa_chunk_stride = (umma_n > 128u) ? 8u : 4u;
                    const uint64_t runtime_idesc_k128 =
                        mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc_k128, 0u, 0u);

                    #pragma unroll 2
                    for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                        shared_storage.full_barriers[stage_idx].wait(phase);
                        ptx::tcgen05_after_thread_sync();

                        const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16u;
                        const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16u;
                        #pragma unroll
                        for (uint32_t k_sub = 0u; k_sub < 2u; ++ k_sub) {
                            const uint32_t slot = take_slot(sf_ring_slot_counter, kMainloopPlan.num_ring_slots);
                            const uint32_t slot_sfa = tmem_base + kTmemStartColOfSFA + slot * kMainloopPlan.cols_per_ring_slot;
                            const uint32_t slot_sfb = slot_sfa + kMainloopPlan.k128_chunks_per_mma * kNumSFATmemCols;
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t c = 0u; c < kMainloopPlan.k128_chunks_per_mma; ++ c) {
                                const uint32_t sf_chunk = k_sub * kMainloopPlan.k128_chunks_per_mma + c;
                                const uint32_t sfa_dst = slot_sfa + c * sfa_chunk_stride;
                                const uint32_t sfb_dst = slot_sfb + c * 4u;
                                #pragma unroll
                                for (uint32_t i = 0u; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                    if (i == 0u or i * kNumUTCCPAlignedElems < task_info.valid_m) {
                                        sf_desc.lo = sfa_lo(stage_idx, sf_chunk * SF_BLOCK_M + i * kNumUTCCPAlignedElems);
                                        if (cute::elect_one_sync()) cute_utccp_t::copy(sf_desc, sfa_dst + i * 4u);
                                    }
                                }
                                #pragma unroll
                                for (uint32_t i = 0u; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                    sf_desc.lo = sfb_lo(stage_idx,
                                        ((kUseShuffledWeights or kUseInterleavedWeights)
                                            ? i * (kNumSFWordsPerStage * kNumUTCCPAlignedElems) + sf_chunk * kNumUTCCPAlignedElems
                                            : sf_chunk * SF_BLOCK_N + i * kNumUTCCPAlignedElems));
                                    if (cute::elect_one_sync()) cute_utccp_t::copy(sf_desc, sfb_dst + i * 4u);
                                }
                            }
                            // 128 FP4 elements = 64 bytes = 4 x 16B units inside the 128B swizzle atom
                            a_desc.lo = a_desc_base_lo + k_sub * 4u;
                            b_desc.lo = b_desc_base_lo + k_sub * 4u;
                            if constexpr (kIsNVFP4) {
                                if (cute::elect_one_sync()) ptx::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                                    b_desc, a_desc, tmem_base + accum_stage_idx * UMMA_N,
                                    k_block_idx > 0u or k_sub > 0u, runtime_idesc_k128,
                                    slot_sfb, slot_sfa);
                            } else {
                                if (cute::elect_one_sync()) ptx::SM100_MMA_MXF4NVF4_BLOCK32_2x1SM_SS::fma(
                                    b_desc, a_desc, tmem_base + accum_stage_idx * UMMA_N,
                                    k_block_idx > 0u or k_sub > 0u, runtime_idesc_k128,
                                    slot_sfb, slot_sfa);
                            }
                        }
                        __syncwarp();
                        empty_barrier_arrive_stage(stage_idx, k_block_idx == num_k_blocks - 1u);
                    }
                }

                // Launch MMAs (full loop for Default/SM107PackedK64, or remainder K=64 stages on SM103UltraK96;
                // statically discarded for SM107K128)
                if constexpr (kMainloopPlan.run_base_loop) {
                    const bool has_k64_tail = k_block_idx < num_k_blocks;
                    DG_STATIC_ASSERT(not (kSplitRings and kStageBothScales), "Split rings stage one scale chunk at a time");
                    #pragma unroll (kStageBothScales ? 1 : 2)
                    for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                        // Wait TMA load completion
                        shared_storage.full_barriers[stage_idx].wait(phase);
                        if constexpr (kSplitRings)
                            shared_storage.act_ring.full[act_stage_idx].wait(act_phase);
                        ptx::tcgen05_after_thread_sync();

                        uint32_t a_desc_base_lo;
                        if constexpr (kSplitRings)
                            a_desc_base_lo = a_desc_lo + act_stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                        else
                            a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                        const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                        const auto copy_scales = [&](uint32_t sf_chunk_idx, uint32_t sfa_tmem_col) {
                            const uint32_t sfb_tmem_col = sfa_tmem_col + kNumSFATmemCols;
                            // UTCCP copy SFA and SFB to TMEM
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            // Blockwise-128 reuses the word UTCCP'd by the group's first K block, activations and weights alike
                            if ((k_block_idx % kNumSFStagesPerLoad) == 0) {
                                #pragma unroll
                                for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                    if (i == 0u or i * kNumUTCCPAlignedElems < task_info.valid_m) {
                                        if constexpr (kSplitRings)
                                            sf_desc.lo = sfa_lo(act_stage_idx, sf_chunk_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems);
                                        else
                                            sf_desc.lo = sfa_lo(stage_idx, sf_chunk_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems);
                                        if (cute::elect_one_sync()) cute_utccp_t::copy(sf_desc, sfa_tmem_col + i * 4);
                                    }
                                }
                                #pragma unroll
                                for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                    sf_desc.lo = sfb_lo(stage_idx,
                                        ((kUseShuffledWeights or kUseInterleavedWeights)
                                            ? i * (kNumSFWordsPerStage * kNumUTCCPAlignedElems) + sf_chunk_idx * kNumUTCCPAlignedElems
                                            : sf_chunk_idx * SF_BLOCK_N + i * kNumUTCCPAlignedElems));
                                    if (cute::elect_one_sync()) cute_utccp_t::copy(sf_desc, sfb_tmem_col + i * 4);
                                }
                            }
                        };
                        if constexpr (kStageBothScales) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kNumSFWordsPerStage; ++ i)
                                copy_scales(i, tmem_base + kTmemStartColOfSFA + i * kNumSFColsPerSlot);
                        }

                        #pragma unroll
                        for (uint32_t sf_chunk_idx = 0; sf_chunk_idx < kNumSFWordsPerStage; ++ sf_chunk_idx) {
                            const uint32_t sf_slot = kStageBothScales ? sf_chunk_idx :
                                (kMainloopPlan.num_base_sf_slots > 1u) ? take_slot(sf_slot_counter, kMainloopPlan.num_base_sf_slots) : 0u;
                            const uint32_t sfa_tmem_col = tmem_base + kTmemStartColOfSFA + sf_slot * kNumSFColsPerSlot;
                            const uint32_t sfb_tmem_col = sfa_tmem_col + kNumSFATmemCols;
                            if constexpr (not kStageBothScales)
                                copy_scales(sf_chunk_idx, sfa_tmem_col);

                            // Issue UMMA
                            if constexpr (kPackedFP4Weights) {
                                // Routed: two K=64 UMMAs per scale word, each reading 64 A bytes and 32 packed B bytes.
                                // Split shared: one K=64 UMMA over the 64-byte A and B rows,
                                // with the two SFs of its half of the SF word
                                auto task_a_desc = is_split_k ? k64_a_desc : a_desc;
                                uint32_t task_a_desc_base_lo;
                                if constexpr (kSplitRings)
                                    task_a_desc_base_lo = (is_split_k ? k64_a_desc_lo : a_desc_lo) + act_stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                                else
                                    task_a_desc_base_lo = (is_split_k ? k64_a_desc_lo : a_desc_lo) + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                                const uint32_t task_b_desc_base_lo = k64_b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                                #pragma unroll
                                for (uint32_t k = 0; k < kNumMMAsPerSFChunk; ++ k) {
                                    if (is_split_k and k > 0)
                                        break;
                                    const uint32_t mma_idx = sf_chunk_idx * kNumMMAsPerSFChunk + k;
                                    const uint32_t sf_id = is_split_k ? (k_block_idx % (BLOCK_K / SHARED_BLOCK_K)) * (SHARED_BLOCK_K / kGranK) :
                                                                        k * (UMMA_K / kGranK);
                                    const auto runtime_instr_desc =
                                        mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sf_id, sf_id);
                                    // A's next scale word starts a new 128B atom across all rows.
                                    // Both halves of packed B fit in the same atom.
                                    const auto a_offset = sf_chunk_idx * LOAD_BLOCK_M * UMMA_BLOCK_K_BYTES + k * UMMA_A_K_BYTES;
                                    task_a_desc.lo = task_a_desc_base_lo + a_offset / 16;
                                    k64_b_desc.lo = task_b_desc_base_lo + mma_idx * UMMA_B_K_BYTES / 16;
                                    if (cute::elect_one_sync()) ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                        k64_b_desc, task_a_desc, tmem_base + accum_stage_idx * UMMA_N,
                                        k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                        sfb_tmem_col, sfa_tmem_col);
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t k = 0; k < kNumMMAsPerSFChunk; ++ k) {
                                    const uint32_t mma_idx = sf_chunk_idx * kNumMMAsPerSFChunk + k;
                                    const uint32_t atom_byte_offset = (mma_idx * UMMA_K_BYTES / UMMA_BLOCK_K_BYTES) * UMMA_BLOCK_K_BYTES;
                                    const uint32_t in_atom_byte_idx = mma_idx * UMMA_K_BYTES - atom_byte_offset;
                                    // Weights and activations share one SF granularity, so the same `sf_id`; blockwise-128
                                    // instead picks one of the word's four per-128 bytes. A/B are swapped on `fma` (A=weight, B=act).
                                    const uint32_t sf_id = kGranK == get_sf_gran_k(kMmaKind) ?
                                        (kIsMXFP4 ? k * 2 : k) : (k_block_idx % kNumSFStagesPerLoad);
                                    const auto runtime_instr_desc =
                                        mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sf_id, sf_id);
                                    a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                        cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, atom_byte_offset * LOAD_BLOCK_M, in_atom_byte_idx);
                                    b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                        cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(b_desc_base_lo, atom_byte_offset * LOAD_BLOCK_N, in_atom_byte_idx);
                                    if constexpr (kIsNVFP4) {
                                        if (cute::elect_one_sync()) ptx::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                                            b_desc, a_desc, tmem_base + accum_stage_idx * UMMA_N,
                                            k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                            sfb_tmem_col, sfa_tmem_col);
                                    } else if constexpr (kIsMXFP4) {
                                        if (cute::elect_one_sync()) ptx::SM100_MMA_MXF4_2x1SM_SS::fma(
                                            b_desc, a_desc, tmem_base + accum_stage_idx * UMMA_N,
                                            k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                            sfb_tmem_col, sfa_tmem_col);
                                    } else {
                                        if (cute::elect_one_sync()) ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                            b_desc, a_desc, tmem_base + accum_stage_idx * UMMA_N,
                                            k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                            sfb_tmem_col, sfa_tmem_col);
                                    }
                                }
                            }
                        }
                        __syncwarp();

                        // Commit to the mbarrier object
                        // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                        if constexpr (kSplitRings) {
                            cutlass::arch::umma_arrive_multicast_2x1SM(
                                reinterpret_cast<uint64_t*>(&shared_storage.act_ring.empty[act_stage_idx]), static_cast<uint16_t>(3));
                            advance_act_stage();
                        }
                        empty_barrier_arrive_stage(stage_idx, k_block_idx == num_k_blocks - 1);
                    }
                    if constexpr (kMainloop == MegaMoEMainloop::SM103UltraK96) {
                        if (has_k64_tail)
                            sf_ring_slot_counter = math::ceil_div(sf_slot_counter, 3u) % kMainloopPlan.num_ring_slots;
                    }
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if (is_leader_cta) {
            scheduler.mainloop(num_tokens, sm_locality_domains);
        } else if constexpr (kFC1Prefetch != MegaMoEFC1Prefetch::None) {
            // The partner can issue prefetches while the leader schedules.
            if (cute::elect_one_sync()) {
                if constexpr (kFC1Prefetch == MegaMoEFC1Prefetch::PairedSlices) {
                    prefetch_fc1(blockIdx.x - 1, 2, 8);
                    prefetch_fc1(blockIdx.x, 10, 8);
                } else {
                    prefetch_fc1(blockIdx.x & ~1u, 0, kPrefetchSlices);
                }
            }
        }
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M_L1` / `STORE_BLOCK_M_L2` size
        //  - Store blocks are further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M_L1 == 0 and WG_BLOCK_M % STORE_BLOCK_M_L2 == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M_L1 % ATOM_M == 0 and STORE_BLOCK_M_L2 % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Subtract one per peer; the peer's completion adds it back
        if (kCombineMode != MegaMoECombineMode::Sentinel and sm_idx == 0 and epilogue_thread_idx < kNumRanks) {
            ptx::red_add_rel_sys(workspace.get_combine_ready_count_ptr(epilogue_thread_idx), uint64_t(-1));
            if constexpr (kBroadcastY)
                ptx::red_add_rel_sys(workspace.get_output_ready_count_ptr(epilogue_thread_idx), uint64_t(-1));
        }

        // Wait for dispatch warps to finish publishing or caching expert counts
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        // Alternates the blockwise-128 amax exchange's barrier phase and buffer parity; both CTAs stay in step
        [[maybe_unused]] uint32_t amax_exchange_idx = 0;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Now we can release the task
            scheduler.release_task_info();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t wg_start_m = epilogue_wg_idx * WG_BLOCK_M;
            const uint32_t num_valid_wg_rows = valid_m <= wg_start_m ? 0u : cute::min(valid_m - wg_start_m, WG_BLOCK_M);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            const uint32_t m_idx = block_idx * BLOCK_M;
            const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;  // Full-pool offset for non-ring metadata
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            uint32_t n_idx = n_block_idx * BLOCK_N;

            const auto release_tmem = [&]() {
                ptx::tcgen05_before_thread_sync();
                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
            };
            // Store blocks are loaded from TMEM into a ring of registers ahead of use
            const auto load_epi_block = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& s, uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                    auto& values = raw_values[s % kNumBuffers][i];
                    const uint32_t tmem_addr = tmem_base + accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + (s * kNumAtomsPerStore + i) * ATOM_M;
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                           values[0], values[1], values[2], values[3]);
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                           values[4], values[5], values[6], values[7]);
                }
            };
            // Issue the loads of store block `s` if it holds valid tokens; the last valid block is waited for right away and
            // the TMEM stage is released, as nothing else will be read from it
            const auto load_epi_block_if_valid = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& s, const uint32_t& num_valid_store_blocks,
                    uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                if (s < num_valid_store_blocks) {
                    load_epi_block(s, raw_values);
                    if (s + 1 == num_valid_store_blocks) {
                        cutlass::arch::fence_view_async_tmem_load();
                        release_tmem();
                    }
                }
            };
            // Prefetch the first `kNumPrefetchStages` store blocks (no wait); a warpgroup without valid tokens releases the stage right away
            const auto prefetch_prologue = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& num_valid_store_blocks, uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                #pragma unroll
                for (uint32_t s = 0; s + 1 < kNumBuffers; ++ s)
                    load_epi_block_if_valid(s, num_valid_store_blocks, raw_values);
                if (num_valid_store_blocks == 0)
                    release_tmem();
            };
            // Before computing store block `s`: wait for its loads (issued `kNumPrefetchStages` iterations earlier, or right
            // here without prefetch), then issue block `s + kNumPrefetchStages` so that it lands while block `s` is processed
            const auto wait_and_prefetch_next = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& s, const uint32_t& num_valid_store_blocks,
                    uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                constexpr uint32_t kNumPrefetchStages = kNumBuffers - 1;
                if constexpr (kNumPrefetchStages == 0)
                    load_epi_block_if_valid(s, num_valid_store_blocks, raw_values);
                cutlass::arch::fence_view_async_tmem_load();
                if constexpr (kNumPrefetchStages > 0)
                    load_epi_block_if_valid(s + kNumPrefetchStages, num_valid_store_blocks, raw_values);
            };

            if (task_info.block_phase == sched::BlockPhase::Linear1 or task_info.block_phase == sched::BlockPhase::SharedLinear1) {
                if (not task_info.is_shared()) {
                    // Wait L2 block empty
                    if constexpr (not kRingCoversFullPool) {
                        const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                        const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * get_ring_wave_idx(pool_block_idx);
                        while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks);
                    }
                }

                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
                float stored_cached_weight = 1.0f;
                float stored_cached_x_scale = 1.0f;

                float2 l1_alpha = {1.0f, 1.0f};
                if constexpr (kWithL1Alphas) {
                    if (not task_info.is_shared())
                        l1_alpha = __ldg(reinterpret_cast<const float2*>(l1_alphas) +
                                         task_info.local_expert_idx);
                }

                // fc2 input global scale; the caller folds the inverse into `l2_alphas`
                float l2_act_gs = 1.0f;
                if constexpr (kWithL2ActScales) {
                    if (not task_info.is_shared())
                        l2_act_gs = __ldg(l2_act_scales + task_info.local_expert_idx);
                }

                constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M_L1 / ATOM_M;
                constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M_L1;
                constexpr uint32_t kNumPrefetchStages = math::constexpr_min(kNumEpiPrefetchStages, kNumStoreBlocks - 1);
                uint32_t raw_values[kNumPrefetchStages + 1][kNumAtomsPerStore][ATOM_M];

                // Store blocks with at least one valid row (the last one may be partial); `<= kNumStoreBlocks` by construction
                const uint32_t num_valid_store_blocks = math::ceil_div(num_valid_wg_rows, STORE_BLOCK_M_L1);
                // Per-row top-k weights and x_scales of the whole task (one per lane per 32 rows), loaded before the TMEM reads
                constexpr uint32_t kNumRowSlices = math::constexpr_ceil_div(WG_BLOCK_M, 32u);
                float prefetched_weights[kNumRowSlices], prefetched_x_scales[kNumRowSlices];
                #pragma unroll
                for (uint32_t w = 0; w < kNumRowSlices; ++ w) {
                    prefetched_weights[w] = 1.0f, prefetched_x_scales[w] = 1.0f;
                    if (w * 32 + lane_idx < num_valid_wg_rows) {
                        const uint32_t row = epilogue_wg_idx * WG_BLOCK_M + w * 32 + lane_idx;
                        if (not kWithPostExpertNorm and not task_info.is_shared())
                            prefetched_weights[w] = *buffer.l1_topk_weights_buffer.get_data_buffer(ring_m_idx + row)
                                .template get_base_ptr<float>();
                        if constexpr (kUseXScales) {
                            prefetched_x_scales[w] = task_info.is_shared() ?
                                *buffer.input_x_scales_buffer.get_data_buffer(m_idx + row).template get_base_ptr<float>() :
                                *buffer.l1_x_scales_buffer.get_data_buffer(ring_m_idx + row).template get_base_ptr<float>();
                        }
                    }
                }
                prefetch_prologue(num_valid_store_blocks, raw_values);

                #pragma unroll
                for (uint32_t s = 0; s < kNumStoreBlocks; ++ s) {
                    if (s >= num_valid_store_blocks)
                        break;
                    wait_and_prefetch_next(s, num_valid_store_blocks, raw_values);
                    auto& store_block_raw_values = raw_values[s % (kNumPrefetchStages + 1)];

                    // Iterate all atoms in the store block
                    float2 activation_values[kNumAtomsPerStore][2];
                    float2 amax_values[kNumAtomsPerStore];
                    uint32_t non_gated_fp8[kNumAtomsPerStore][2];
                    uint2 non_gated_sf[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load weights from global into register cache per 32 tokens
                        // NOTES: the post-expert norm applies the top-k weight in the combine
                        DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        if (not kUsePowLU and not kWithPostExpertNorm and not task_info.is_shared() and
                            (j * ATOM_M) % 32 == 0 and
                            (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                            stored_cached_weight = prefetched_weights[(j * ATOM_M) / 32];
                        }

                        // Per-token L1 input outer scales, cached like the topk weights.
                        // Routed rows read the ring copy made at dispatch; shared rows
                        // read the local input scales directly.
                        if constexpr (kUseXScales) {
                            if ((j * ATOM_M) % 32 == 0 and
                                (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                                stored_cached_x_scale = prefetched_x_scales[(j * ATOM_M) / 32];
                            }
                        }
                        const float2 x_scales = kUseXScales ? float2{
                            ptx::exchange(stored_cached_x_scale, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                            ptx::exchange(stored_cached_x_scale, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                        } : float2{1.0f, 1.0f};
                        const float2 gate_scales = kWithL1Alphas ?
                            __fmul2_rn(x_scales, {l1_alpha.x, l1_alpha.x}) : x_scales;
                        const float2 up_scales = kWithL1Alphas ?
                            __fmul2_rn(x_scales, {l1_alpha.y, l1_alpha.y}) : x_scales;

                        // Load weights from register cache
                        float2 weights = {1.0f, 1.0f};
                        if constexpr (not kUsePowLU and not kWithPostExpertNorm) {
                            weights = {
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                            };
                        }
                        if constexpr (kWithL2ActScales)
                            weights = __fmul2_rn(weights, {l2_act_gs, l2_act_gs});

                        float2 act[kIsGated ? 2 : 4];
                        if constexpr (kIsGated) {
                            // Apply the selected activation: SwiGLU, OAI SwiGLU, or Kimi-K3 SiTU
                            // SiTU:
                            //   act = kSituBeta * tanh(gate/kSituBeta) * sigmoid(gate)
                            //   up' = kSituLinearBeta * tanh(up/kSituLinearBeta)
                            auto fp32_values = reinterpret_cast<float2*>(store_block_raw_values[i]);
                            // Row-shuffled keeps `row ^ 8` and up/gate 16-row blocks load up first, so up precedes gate
                            constexpr uint32_t kGateSlot = (kUseShuffledWeights or kUseUpGateBlock16) ? 1u : 0u;
                            constexpr uint32_t kUpSlot = 1u - kGateSlot;
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                if constexpr (kUseXScales or kWithL1Alphas) {
                                    fp32_values[k * 2 + kGateSlot] = __fmul2_rn(fp32_values[k * 2 + kGateSlot], gate_scales);
                                    fp32_values[k * 2 + kUpSlot] = __fmul2_rn(fp32_values[k * 2 + kUpSlot], up_scales);
                                }
                                auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + kGateSlot]);
                                auto bf16_up =   __float22bfloat162_rn(fp32_values[k * 2 + kUpSlot]);

                                if constexpr (kUsePowLU) {
                                    const auto gate = __bfloat1622float2(bf16_gate);
                                    const auto up = __bfloat1622float2(bf16_up);
                                    const auto activate = [](float x, float u) {
                                        const float numerator = x > 0.f
                                            ? expf(__fdiv_rn(3.5f, __fsqrt_rn(x) + 1.f) * logf(x)) : x;
                                        const float g = __fdiv_rn(numerator, 1.f + expf(-x));
                                        return fminf(g, kActivationClamp) *
                                               fmaxf(-kActivationClamp, fminf(u, kActivationClamp));
                                    };
                                    // Round the unweighted activation to BF16 before quantizing it for W2.
                                    act[k] = __bfloat1622float2(__float22bfloat162_rn(
                                        make_float2(activate(gate.x, up.x), activate(gate.y, up.y))));
                                    continue;
                                }

                                // Clamp (SwiGLU-with-limit only; SiTU soft-clips below)
                                if constexpr (not kUseSitu and kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                    bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                    bf16_up = ptx::clamp_bf16x2_no_nan(bf16_up, {kActivationClamp, kActivationClamp});
                                }

                                constexpr bool kIsOAISwiGLU = kSwiGLUAlpha != 0.0f;
                                auto gate = ptx::cvt_bf16x2_to_fp32x2(bf16_gate);
                                auto up = ptx::cvt_bf16x2_to_fp32x2(bf16_up);
                                if constexpr (kUseSitu) {
                                    // Tanh-bounded gate and soft-clipped up branch.
                                    gate = sm100_fp8_fp4_mega_moe_situ_gate<kFastMath, kSituBeta, kSituLinearBeta>(gate);
                                    up = sm100_fp8_fp4_mega_moe_situ_up<kFastMath, kSituBeta, kSituLinearBeta>(up);
                                } else {
                                    // SwiGLU: silu(gate) * up
                                    const auto sigmoid_in = kIsOAISwiGLU ?
                                        __fmul2_rn(gate, {kSwiGLUAlpha, kSwiGLUAlpha}) : gate;
                                    const auto neg_gate_exp = kFastMath ?
                                        math::fast_exp_ftz(make_float2(-sigmoid_in.x, -sigmoid_in.y)) :
                                        make_float2(expf(-sigmoid_in.x), expf(-sigmoid_in.y));
                                    const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                                    float2 sig;
                                    if constexpr (kFastMath) {
                                        sig = {math::fast_rcp(denom.x), math::fast_rcp(denom.y)};
                                    } else {
                                        sig = {1.0f / denom.x, 1.0f / denom.y};
                                    }
                                    gate = __fmul2_rn(gate, sig);
                                    if constexpr (kIsOAISwiGLU)
                                        up = __fadd2_rn(up, {1.0f, 1.0f});
                                }
                                act[k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                            }
                        } else {
                            const auto raw = reinterpret_cast<const float2*>(store_block_raw_values[i]);
                            #pragma unroll
                            for (uint32_t k = 0; k < 4; ++ k) {
                                const float2 r = {fmaxf(raw[k].x, 0.0f), fmaxf(raw[k].y, 0.0f)};
                                act[k] = __fmul2_rn(__fmul2_rn(r, r), weights);
                            }
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < (kIsGated ? 2 : 4); ++ k) {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(act[k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(act[k].y));
                        }

                        // Amax reduction (warp-level)
                        const float2 amax = {
                            math::warp_reduce<4, true>(thread_local_amax.x, math::ReduceMax<float>()),
                            math::warp_reduce<4, true>(thread_local_amax.y, math::ReduceMax<float>())
                        };
                        if constexpr (kIsGated) {
                            activation_values[i][0] = act[0];
                            activation_values[i][1] = act[1];
                            amax_values[i] = amax;
                            // Reduce amax (warp-pair-level)
                            if (not kIsNVFP4 and lane_idx < 4)
                                shared_storage.amax_reduction[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax;
                        } else {
                            float2 sf, sf_inv;
                            math::get_e4m3_sf_and_sf_inv(amax, sf, sf_inv);
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                const float2 first = __fmul2_rn(act[k * 2], sf_inv);
                                const float2 second = __fmul2_rn(act[k * 2 + 1], sf_inv);
                                const auto fp8x4 = __nv_fp8x4_e4m3(make_float4(first.x, first.y, second.x, second.y));
                                non_gated_fp8[i][k] = *reinterpret_cast<const uint32_t*>(&fp8x4);
                            }
                            non_gated_sf[i] = {*reinterpret_cast<const uint32_t*>(&sf.x) >> 23,
                                               *reinterpret_cast<const uint32_t*>(&sf.y) >> 23};
                        }
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `shared_storage.amax_reduction`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait_read<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Blockwise-128 quantizes the L2 activations over a 128-element K group spanning both CTAs
                    // (64 columns each): merge this CTA's two warp pairs, then exchange with the peer for the cluster max
                    if constexpr (kL2AmaxPer128) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            #pragma unroll
                            for (uint32_t w = 0; w < 4; ++ w) {
                                const float2 w_amax = shared_storage.amax_reduction[epilogue_wg_idx * 4 + w][i * (ATOM_M / 2) + lane_idx % 4];
                                amax_values[i].x = cute::max(amax_values[i].x, w_amax.x);
                                amax_values[i].y = cute::max(amax_values[i].y, w_amax.y);
                            }
                        }

                        const uint32_t parity = amax_exchange_idx & 1;
                        const uint32_t exchange_phase = (amax_exchange_idx >> 1) & 1;
                        auto& exchange_barrier = shared_storage.amax_exchange_barriers[epilogue_wg_idx][parity];
                        if (warp_idx_in_wg == 0) {
                            if (lane_idx == 0)
                                exchange_barrier.arrive_and_expect_tx(
                                    kNumAtomsPerStore * 4 * static_cast<uint32_t>(sizeof(float4)));
                            if (lane_idx < 4) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                                    const float4 shipped = {amax_values[i].x, amax_values[i].y, 0.0f, 0.0f};
                                    ptx::st_async_cluster(shared_storage.amax_exchange[epilogue_wg_idx][parity][i] + lane_idx,
                                                          shipped, is_leader_cta ? 1u : 0u, exchange_barrier);
                                }
                            }
                        }
                        exchange_barrier.wait(exchange_phase);
                        amax_exchange_idx += 1;

                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            const float4 peer_amax = shared_storage.amax_exchange[epilogue_wg_idx][parity][i][lane_idx % 4];
                            amax_values[i].x = cute::max(amax_values[i].x, peer_amax.x);
                            amax_values[i].y = cute::max(amax_values[i].y, peer_amax.y);
                        }
                    }

                    // Cast into the L1 output dtype and store into shared memory
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        uint2 sf_bits;
                        if constexpr (not kIsGated) {
                            const auto smem_base = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx]);
                            const uint32_t row = lane_idx % 8;
                            const uint32_t col = warp_idx_in_wg * 2 + lane_idx / 8;
                            const auto smem_ptr = smem_base + i * ATOM_M * L1_OUT_BLOCK_N_BYTES
                                + row * L1_OUT_BLOCK_N_BYTES + (col ^ row) * kNumBankGroupBytes;
                            ptx::SM100_U8x8_STSM_T<uint32_t>::copy(non_gated_fp8[i][0], non_gated_fp8[i][1], smem_ptr);
                            sf_bits = non_gated_sf[i];
                        } else {
                            // Calculate SF
                            float2 sf, sf_inv;
                            if constexpr (kIsNVFP4) {
                                math::get_nvfp4_sf_and_sf_inv(amax_values[i], sf, sf_inv, sf_bits);
                            } else {
                                // Reduce amax (warp-pair-level)
                                const float2 wp_amax =
                                    shared_storage.amax_reduction[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                                amax_values[i].x = cute::max(amax_values[i].x, wp_amax.x);
                                amax_values[i].y = cute::max(amax_values[i].y, wp_amax.y);
                                if constexpr (kIsMXFP4)
                                    math::get_e2m1_sf_and_sf_inv(amax_values[i], sf, sf_inv);
                                else
                                    math::get_e4m3_sf_and_sf_inv(amax_values[i], sf, sf_inv);
                                sf_bits = {*reinterpret_cast<const uint32_t*>(&sf.x) >> 23,
                                           *reinterpret_cast<const uint32_t*>(&sf.y) >> 23};
                            }

                            // Cast
                            const float2 first = __fmul2_rn(activation_values[i][0], sf_inv);
                            const float2 second = __fmul2_rn(activation_values[i][1], sf_inv);

                            const auto smem_base = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx])
                                + i * ATOM_M * L1_OUT_BLOCK_N_BYTES;
                            if constexpr (kIsFP4Acts) {
                                const uint32_t packed = math::cast_into_e2m1x2_pairs(first, second);
                                // Per-lane byte stores: a shuffle-packed STS.32 can save the bank conflicts, but its 4 shuffles
                                // per atom cost more in this epilogue than the conflicts do
                                const uint32_t byte_in_row = warp_idx_in_wg * (L1_OUT_BLOCK_N_BYTES / 4) + lane_idx / 4;
                                #pragma unroll
                                for (uint32_t t = 0; t < 2; ++ t) {
                                    const uint32_t row = (lane_idx % 4) * 2 + t;
                                    // 32B swizzle: 2 bank groups, XOR-ed by `row / 4`
                                    const uint32_t swizzled_byte =
                                        ((byte_in_row / kNumBankGroupBytes) ^ ((row / 4) & 1)) * kNumBankGroupBytes +
                                        byte_in_row % kNumBankGroupBytes;
                                    smem_base[row * L1_OUT_BLOCK_N_BYTES + swizzled_byte] =
                                        static_cast<uint8_t>(packed >> (t * 8));
                                }
                            } else {
                                auto fp8x4_values = __nv_fp8x4_e4m3(make_float4(first.x, first.y, second.x, second.y));
                                if constexpr (kUseShuffledWeights) {
                                    // Row-shuffled L1: lane group `r` holds channels (2r, 2r + 1) of its warp, the store takes (r, r + 8)
                                    const uint32_t src_lane = (lane_idx / 8) * 4 + lane_idx % 4;
                                    const uint32_t lo = __shfl_sync(0xffffffff, fp8x4_values.__x, src_lane);
                                    const uint32_t hi = __shfl_sync(0xffffffff, fp8x4_values.__x, src_lane + 16);
                                    fp8x4_values.__x = __byte_perm(lo, hi, (lane_idx / 4) % 2 ? 0x7632 : 0x5410);
                                }

                                // STSM
                                uint32_t row = lane_idx;
                                uint32_t col = warp_idx_in_wg;
                                const auto smem_ptr = smem_base
                                    + row * L1_OUT_BLOCK_N_BYTES
                                    // Use 64B swizzle for SwiGLU, so divided by 2
                                    + (col ^ (row / 2)) * kNumBankGroupBytes;
                                ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);
                            }
                        }

                        // These paths own all four SF bytes; the preceding barrier protects the previous flush.
                        if constexpr (kIsNVFP4 or not kIsGated) {
                            if (lane_idx < 4u) {
                                auto* sf_smem = reinterpret_cast<uint8_t*>(
                                    shared_storage.amax_reduction[epilogue_wg_idx * 4]);
                                const uint32_t row0 = i * ATOM_M + lane_idx * 2u;
                                sf_smem[row0 * 4u + warp_idx_in_wg] = static_cast<uint8_t>(sf_bits.x);
                                sf_smem[(row0 + 1u) * 4u + warp_idx_in_wg] = static_cast<uint8_t>(sf_bits.y);
                            }
                        } else if ((kL2AmaxPer128 ? (is_leader_cta and warp_idx_in_wg == 0) :
                                                    (warp_idx_in_wg % 2 == 0)) and lane_idx < 4) {
                            const uint32_t sf_group_idx =
                                kL2AmaxPer128 ? task_info.n_cluster_idx
                                              : n_block_idx * 2 + warp_idx_in_wg / 2;
                            const uint32_t k_uint_idx = sf_group_idx / 4;
                            const uint32_t byte_idx = sf_group_idx % 4;
                            const uint64_t mn_stride = static_cast<uint64_t>(
                                task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens) * sizeof(uint32_t);
                            const auto sf_base_ptr = task_info.is_shared() ?
                                buffer.shared_l2_sf_buffer.get_base_ptr<uint8_t>() : buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
                            const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L1 + i * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            const auto sf_token_idx = block_idx * SF_BLOCK_M
                                + transform_sf_token_idx(token_base_idx) + (lane_idx * 2) * 4;
                            const uint64_t sf_addr = k_uint_idx * mn_stride
                                + static_cast<uint64_t>(sf_token_idx) * sizeof(uint32_t) + byte_idx;
                            sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_bits.x);
                            sf_base_ptr[sf_addr + 4 * sizeof(uint32_t)] =
                                static_cast<uint8_t>(sf_bits.y);
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    if constexpr (kIsNVFP4 or not kIsGated) {
                        if (warp_idx_in_wg == 0u) {
                            const auto* sf_smem_u32 = reinterpret_cast<const uint32_t*>(
                                shared_storage.amax_reduction[epilogue_wg_idx * 4]);
                            const uint64_t mn_stride_u32 = task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens;
                            auto* sf_u32_ptr = task_info.is_shared() ?
                                buffer.shared_l2_sf_buffer.get_base_ptr<uint32_t>() : buffer.l2_sf_buffer.get_base_ptr<uint32_t>();
                            const uint32_t row_base = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L1;
                            #pragma unroll
                            for (uint32_t r = lane_idx; r < STORE_BLOCK_M_L1; r += 32u) {
                                const uint32_t sf_token_idx = block_idx * SF_BLOCK_M + transform_sf_token_idx(row_base + r);
                                sf_u32_ptr[n_block_idx * mn_stride_u32 + sf_token_idx] = sf_smem_u32[r];
                            }
                        }
                    }

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N_BYTES;
                        const auto tensor_map_l1_output_ptr = task_info.is_shared() ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            tensor_map_l1_output_ptr,
                            shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                            out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L1);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        ptx::red_add_rel(
                            workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    } else {
                        if constexpr (kUseAsyncL2Release)
                            L2KBlockDependency::arrive_async(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx, pool_block_idx / kNumRingBlocks);
                        else
                            L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

                        // Increment L1 empty count for this physical slot (one per N block)
                        ptx::red_add(
                            workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                    }
                }
                __syncwarp();
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if constexpr (not kRingCoversFullPool) {
                    if (not task_info.is_shared()) {
                        if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                            ptx::red_add(
                                workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
                        }
                    }
                }
                __syncwarp();

                constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M_L2 / ATOM_M;
                constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M_L2;
                constexpr uint32_t kNumPrefetchStages = math::constexpr_min(kNumEpiPrefetchStages, kNumStoreBlocks - 1);
                uint32_t raw_values[kNumPrefetchStages + 1][kNumAtomsPerStore][ATOM_M];

                // Store blocks with at least one valid row (the last one may be partial); `<= kNumStoreBlocks` by construction
                const uint32_t num_valid_store_blocks = math::ceil_div(num_valid_wg_rows, STORE_BLOCK_M_L2);
                prefetch_prologue(num_valid_store_blocks, raw_values);

                float l2_alpha = 1.0f;
                if constexpr (kWithL2Alphas) {
                    if (not task_info.is_shared())
                        l2_alpha = __ldg(l2_alphas + task_info.local_expert_idx);
                }

                // Per-expert post-norm gain for this lane's 8 output columns `n_idx + (lane % 16) * 8 + [0, 8)`
                float2 expert_gains[kPostNormPerExpertWeight ? 4 : 1];
                if constexpr (kPostNormPerExpertWeight) {
                    const auto gain_ptr = reinterpret_cast<const float4*>(
                        post_expert_norm_weight + static_cast<size_t>(task_info.local_expert_idx) * kHidden +
                        n_idx + (lane_idx % 16) * 8);
                    const float4 g0 = __ldg(gain_ptr), g1 = __ldg(gain_ptr + 1);
                    expert_gains[0] = {g0.x, g0.y}, expert_gains[1] = {g0.z, g0.w};
                    expert_gains[2] = {g1.x, g1.y}, expert_gains[3] = {g1.z, g1.w};
                }

                // Up to 4 atoms per store block, read the source metadata one store block ahead (wider ones would spill)
                constexpr bool kSrcMetadataAhead = kNumAtomsPerStore <= 4;
                // Source metadata of this warp's rows (2 per atom) of store block `s`; only the read-ahead path keeps a
                // per-task base pointer live across the store loop
                const auto* block_src_metadata = workspace.get_token_src_metadata_ptr(pool_m_idx);
                const auto load_src_metadata = [&](const uint32_t& s, layout::TokenSrcMetadata (&metadata)[kNumAtomsPerStore]) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            metadata[j] = task_info.is_shared() ?
                                layout::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block,
                                                         kNumTopk | (kUseSentinel ? kSentinelBit : 0u)) :
                                kSrcMetadataAhead ? block_src_metadata[m_idx_in_block] :
                                                    *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                };
                layout::TokenSrcMetadata next_src_metadata[kNumAtomsPerStore];
                if (kSrcMetadataAhead and num_valid_store_blocks > 0)
                    load_src_metadata(0, next_src_metadata);

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < kNumStoreBlocks; ++ s) {
                    if (s >= num_valid_store_blocks)
                        break;
                    wait_and_prefetch_next(s, num_valid_store_blocks, raw_values);
                    auto& store_block_raw_values = raw_values[s % (kNumPrefetchStages + 1)];

                    // This store block's source metadata (read one store block ahead if enabled, then the next one's is issued)
                    layout::TokenSrcMetadata cached_src_metadata[kNumAtomsPerStore];
                    if constexpr (kSrcMetadataAhead) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j)
                            cached_src_metadata[j] = next_src_metadata[j];
                        if (s + 1 < num_valid_store_blocks)
                            load_src_metadata(s + 1, next_src_metadata);
                    } else {
                        load_src_metadata(s, cached_src_metadata);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        if constexpr (kWithL2Alphas) {
                            auto fp32_values = reinterpret_cast<float*>(store_block_raw_values[i]);
                            #pragma unroll
                            for (uint32_t v = 0; v < ATOM_M; ++ v)
                                fp32_values[v] *= l2_alpha;
                        }

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        auto& values = store_block_raw_values[i];
                        const auto smem_atom = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M_L2 * kSwizzleCDMode + i * ATOM_M * kSwizzleCDMode;
                        const uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        // 128B-swizzled row address
                        const auto smem_row = [&](const uint32_t& row) { return smem_atom + row * kSwizzleCDMode + (col ^ row) * kNumBankGroupBytes; };
                        if constexpr (kUseShuffledWeights) {
                            // TRT rows: GMEM row `8 * i1 + i2` of each 32 is channel `4 * i2 + i1`, so this lane holds 4 consecutive channels per token
                            #pragma unroll
                            for (uint32_t t = 0; t < 2; ++ t) {
                                ptx::st_shared(smem_row(lane_idx % 4 * 2 + t) + lane_idx / 4 % 2 * 8,
                                               math::cast_into_bf16_and_pack(values[t], values[2 + t]),
                                               math::cast_into_bf16_and_pack(values[4 + t], values[6 + t]));
                            }
                        } else {
                            ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                                math::cast_into_bf16_and_pack(values[0], values[1]), math::cast_into_bf16_and_pack(values[2], values[3]),
                                math::cast_into_bf16_and_pack(values[4], values[5]), math::cast_into_bf16_and_pack(values[6], values[7]),
                                smem_row(lane_idx % 8));
                        }
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t row_in_store = j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        const auto& [dst_rank_idx, dst_token_idx, tagged_topk_idx] = cached_src_metadata[j];
                        const uint32_t dst_topk_idx = tagged_topk_idx & ~kSentinelBit;

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M_L2 * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write into remote
                        if constexpr (kUseFp8Combine) {
                            // BF16 (in `packed`) -> FP8 E4M3 + one UE8M0 SF per row tile.
                            // 16 lanes (lane_idx & ~15u) cover one row's BLOCK_N=128
                            // elements (8 BF16 each), so the per-row amax is a reduction
                            // over that 16-lane group.
                            const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                            float2 vals[4];
                            float local_amax = 0.0f;
                            float partial_sq = 0.0f;
                            #pragma unroll
                            for (uint32_t q = 0; q < 4; ++q) {
                                const float2 vf = __bfloat1622float2(bf_pairs[q]);
                                if constexpr (kPostNormPerExpertWeight) {
                                    // Pre-gain sum of squares for norm, then ship `x * g_e` quantized to FP8.
                                    partial_sq = __fmaf_rn(vf.x, vf.x, partial_sq);
                                    partial_sq = __fmaf_rn(vf.y, vf.y, partial_sq);
                                    vals[q] = __fmul2_rn(vf, expert_gains[q]);
                                } else {
                                    vals[q] = vf;
                                }
                                local_amax = cute::max(local_amax, cute::abs(vals[q].x));
                                local_amax = cute::max(local_amax, cute::abs(vals[q].y));
                            }
                            // A 16-lane mask, not `0xffffffff`: the `m_idx_in_block >= valid_m`
                            // break above can retire the other half-warp on padding rows, and a
                            // full-warp shuffle would then wait on lanes that have already exited.
                            const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16));
                            #pragma unroll
                            for (uint32_t d = 1; d < 16; d <<= 1) {
                                local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, d));
                                if constexpr (kPostNormPerExpertWeight)
                                    partial_sq += __shfl_xor_sync(row_mask, partial_sq, d);
                            }

                            const int log2_ceil = math::fast_log2_ceil(local_amax * (1.0f / 448.0f));
                            const float sf_inv = math::fast_pow2(-log2_ceil);
                            const uint8_t sf_byte = static_cast<uint8_t>(log2_ceil + 127);

                            const float4 lo = {vals[0].x * sf_inv, vals[0].y * sf_inv, vals[1].x * sf_inv, vals[1].y * sf_inv};
                            const float4 hi = {vals[2].x * sf_inv, vals[2].y * sf_inv, vals[3].x * sf_inv, vals[3].y * sf_inv};
                            const __nv_fp8x4_e4m3 fp8_lo(lo);
                            const __nv_fp8x4_e4m3 fp8_hi(hi);
                            const uint64_t fp8_uint64 =
                                (uint64_t(fp8_lo.__x)) |
                                (uint64_t(fp8_hi.__x) << 32);

                            // Write 8 FP8 bytes (uint64) to remote, replacing
                            // the BF16 16-byte write.
                            const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                            const auto dst_ptr = math::advance_ptr<uint64_t>(
                                dst_token.get_base_ptr(),
                                n_idx * static_cast<uint32_t>(sizeof(uint8_t)) +
                                (lane_idx % 16) * static_cast<uint32_t>(sizeof(uint64_t)));
                            *sym_buffer.map(dst_ptr, dst_rank_idx) = fp8_uint64;

                            // 1 SF byte per row tile, written by lane 0 of the 16-lane group.
                            if ((lane_idx & 15u) == 0) {
                                const auto sf_token = buffer.combine_sf_buffer.get_rank_buffer(dst_topk_idx)
                                                     .get_data_buffer(dst_token_idx);
                                const auto sf_ptr = math::advance_ptr<uint8_t>(
                                    sf_token.get_base_ptr(),
                                    n_block_idx * static_cast<uint32_t>(sizeof(uint8_t)));
                                *sym_buffer.map(sf_ptr, dst_rank_idx) = sf_byte;

                                if constexpr (kPostNormPerExpertWeight) {
                                    if (not task_info.is_shared()) {
                                        const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr(
                                            dst_token_idx, dst_topk_idx);
                                        if constexpr (kNumRanks == 1) {
                                            atomicAdd(sum_sq_ptr, partial_sq);
                                        } else {
                                            ptx::red_add_sys(
                                                sym_buffer.map(sum_sq_ptr, dst_rank_idx), partial_sq);
                                        }
                                    }
                                }
                            }
                        } else {
                            // Default BF16 path (16 bytes/lane = 8 BF16).
                            const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                            const auto dst_ptr = math::advance_ptr<float4>(
                                dst_token.get_base_ptr(),
                                n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                            if constexpr (kPostNormPerExpertWeight) {
                                // Ship `x * g_e`; the sum of squares below stays on pre-gain `packed` (norm, then gain).
                                float4 gained;
                                const auto in_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                                const auto out_pairs = reinterpret_cast<nv_bfloat162*>(&gained);
                                #pragma unroll
                                for (uint32_t q = 0; q < 4; ++ q)
                                    out_pairs[q] = __float22bfloat162_rn(__fmul2_rn(__bfloat1622float2(in_pairs[q]), expert_gains[q]));
                                *sym_buffer.map(dst_ptr, dst_rank_idx) = gained;
                            } else if (tagged_topk_idx & kSentinelBit) {
                                const auto ptr = sym_buffer.map(combine_slot(dst_token_idx, dst_topk_idx) +
                                    n_idx / 8 + lane_idx % 16, dst_rank_idx);
                                const auto v = *reinterpret_cast<const uint4*>(&packed);
                                asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                                             :: "l"(ptr), "r"(encode_pair(v.x)), "r"(encode_pair(v.y)),
                                                "r"(encode_pair(v.z)), "r"(encode_pair(v.w)) : "memory");
                            } else if (wants_atomic_reply(dst_rank_idx, task_info.local_expert_idx)) {
                                auto* const remote_dst = sym_buffer.map(
                                    atomic_buffer() + dst_token_idx * (kHidden / 8) + n_idx / 8u + (lane_idx % 16), dst_rank_idx);
                                const auto* const words = reinterpret_cast<const uint32_t*>(&packed);
                                asm volatile("red.relaxed.sys.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                                             :: "l"(remote_dst), "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]));
                            } else {
                                *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                            }

                            // Per-expert gains store `gained` (x * g_e); norm squares pre-gain `packed`.
                            if constexpr (kFusedPostNormPartials) {
                                if (not task_info.is_shared()) {
                                    const uint32_t elem_base = n_idx + (lane_idx % 16) * 8;
                                    const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                                    float partial = 0.0f;
                                    #pragma unroll
                                    for (uint32_t q = 0; q < 4; ++ q) {
                                        const float2 vf = __bfloat1622float2(bf_pairs[q]);
                                        float a = vf.x, b = vf.y;
                                        // Weight-first normalizes `w * x`
                                        if constexpr (kPostNormHasWeight and kPostNormWeightFirst) {
                                            a *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 0);
                                            b *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 1);
                                        }
                                        partial = __fmaf_rn(a, a, partial);
                                        partial = __fmaf_rn(b, b, partial);
                                    }
                                    // 16-lane mask: the `valid_m` break can retire the other half-warp
                                    const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16));
                                    #pragma unroll
                                    for (uint32_t d = 1; d < 16; d <<= 1)
                                        partial += __shfl_xor_sync(row_mask, partial, d);
                                    if ((lane_idx & 15u) == 0) {
                                        const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr(
                                            dst_token_idx, dst_topk_idx);
                                        if constexpr (kNumRanks == 1) {
                                            atomicAdd(sum_sq_ptr, partial);
                                        } else {
                                            // System scope: the accumulator is in a peer's workspace
                                            ptx::red_add_sys(
                                                sym_buffer.map(sum_sq_ptr, dst_rank_idx), partial);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(tmem_base, kNumTmemCols);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        constexpr uint32_t kNumChunks = kNumCombineChunks;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        constexpr uint32_t kNumPostNormWeightsSmemBytes = (kPostNormInCombine and kPostNormHasWeight) ? kHidden * sizeof(float) : 0;
        constexpr uint32_t kNumRMSSumSqBytes = (kWithRMSNorm and kNumChunks > 1) ? 2 * kNumEpilogueWarps * sizeof(float) : 0;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(not kIsOutputMXFP8 or (kHidden % 128 == 0 and (kHidden / kNumChunks) % 128 == 0),
                         "MXFP8 output requires chunk hidden divisible by 128");
        DG_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes + kNumPostNormWeightsSmemBytes + kNumRMSWeightsSmemBytes + kNumRMSSumSqBytes <= kNumReusableSmemBytes,
                         "Combine buffers exceed reusable shared memory");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");

        constexpr uint32_t kNumElemsPerLoadUint4 = kUseFp8Combine ? 16u : 8u;
        constexpr uint32_t kNumRowLoadBytes = kUseFp8Combine ? kNumHiddenBytes / 2 : kNumHiddenBytes;
        constexpr uint32_t kNumRowLoadUint4PerLane = kNumRowLoadBytes / sizeof(uint4) / 32;
        DG_STATIC_ASSERT(not kWithPostExpertNorm or
                         kNumRowLoadUint4PerLane * 32 * sizeof(uint4) == kNumRowLoadBytes,
                         "Hidden is not a whole number of 16-byte vectors per lane");

        // Per-warp load buffers and optional broadcast staging, followed by norm weights and partial sums
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + 2 * kNumEpilogueWarps) * kNumChunkBytes);
        const auto smem_norm_w = math::advance_ptr<float4>(smem_buffer, kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes);
        const auto smem_rms_weights = math::advance_ptr<float>(smem_norm_w, kNumPostNormWeightsSmemBytes);
        const auto rms_sum_sq = math::advance_ptr<float>(smem_rms_weights, kNumRMSWeightsSmemBytes);
        uint32_t rms_stage_idx = 0;

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        const auto load_norm_w = [&](const uint32_t& j, const uint32_t& h) -> float4 {
            return smem_norm_w[(j * 2 + h) * 32 + lane_idx];
        };
        // A CTA without combine tokens (`sm_idx >= num_tokens`, one chunk) skips the copies
        if constexpr (kPostNormInCombine and kPostNormHasWeight) {
            for (uint32_t i = epilogue_thread_idx; sm_idx < num_tokens and i < kHidden / 4; i += kNumEpilogueThreads) {
                const uint32_t j = i / 64, h = (i / 32) % 2, l = i % 32;
                ptx::cp_async_cg<256>(reinterpret_cast<const uint4*>(post_expert_norm_weight + (j * 32 + l) * 8 + h * 4),
                                      reinterpret_cast<uint4*>(smem_norm_w + i));
            }
        }
        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");

        if constexpr (kUseLowLatencyPath or (kSharedSentinel and kCombineMode == MegaMoECombineMode::Sentinel)) {
            ptx::arrive_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        } else {
            const bool notify_peer = needs_combine_signal(epilogue_thread_idx);
            comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
                workspace, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );
            if (notify_peer)
                signal_peer(epilogue_thread_idx);

            // Post norm: wait for this thread's weight copies; the barrier below makes them visible to the other warps
            if constexpr (kPostNormInCombine and kPostNormHasWeight)
                asm volatile("cp.async.wait_all;" ::: "memory");

            // Barrier with dispatch warps, so that they can do clean workspace
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        }

        if constexpr (kCombineMode == MegaMoECombineMode::Atomic) {
            const uint32_t total_u4 = num_tokens * (kHidden / 8u);
            const uint32_t num_comb_sms = math::ceil_div(total_u4, kNumEpilogueThreads);
            if (sm_idx < num_comb_sms) {
                if (epilogue_thread_idx < kNumRanks) {
                    const auto ready_ptr = workspace.get_combine_ready_count_ptr(epilogue_thread_idx);
                    while (ptx::ld_acq_sys(ready_ptr) != 0);
                }
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                auto* const accum_u4 = atomic_buffer();
                auto* const y_u4 = reinterpret_cast<uint4*>(y);
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t u = sm_idx * kNumEpilogueThreads + epilogue_thread_idx;
                     u < total_u4; u += kNumSMs * kNumEpilogueThreads) {
                    y_u4[u] = accum_u4[u];
                    accum_u4[u] = zero4;
                }
            }
        } else if constexpr (kCombineMode == MegaMoECombineMode::Sentinel) {
            combine_stripes(epilogue_warp_idx * kNumSMs + sm_idx);
        } else {

        // Cache RMSNorm weights once as FP32 in shared memory only when not using direct L1-cached uint4 loads
        constexpr bool kDirectRMSWeightLoad = kWithRMSNorm and not kIsOutputFP32 and not kUseFp8Combine;
        if constexpr (kWithRMSNorm and not kDirectRMSWeightLoad) {
            for (uint32_t i = epilogue_thread_idx; i < kHidden; i += kNumEpilogueThreads) {
                const float w = kIsOutputFP32 ?
                    reinterpret_cast<const float*>(combine_epilogue.rms_weights)[i] :
                    __bfloat162float(reinterpret_cast<const nv_bfloat16*>(combine_epilogue.rms_weights)[i]);
                smem_rms_weights[i] = w + combine_epilogue.rms_weight_offset;
            }
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        }

        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        uint64_t known_ready_ranks = 0;
        // RMSNorm keeps a token's chunks in adjacent warps of one CTA
        constexpr uint32_t kNumWarpsPerCombineGroup = kWithRMSNorm ? kNumChunks : 1;
        DG_STATIC_ASSERT((kNumSMs * kNumEpilogueWarps) % kNumChunks == 0, "The combine stride must keep the chunk index");
        const uint32_t first_token_chunk_idx =
            (epilogue_warp_idx / kNumWarpsPerCombineGroup * kNumSMs + sm_idx) * kNumWarpsPerCombineGroup +
            epilogue_warp_idx % kNumWarpsPerCombineGroup;
        for (uint32_t token_chunk_idx = first_token_chunk_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumSMs * kNumEpilogueWarps) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = token_chunk_idx % kNumChunks;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Wait for the ranks of the selected experts to finish their L2 writes
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const uint32_t peer_rank = is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0u;
            const uint64_t peer_rank_bit = (kNumRanks <= 64 and is_routed) ? (1ull << peer_rank) : 0ull;
            const auto peer_ready_ptr = workspace.get_combine_ready_count_ptr(peer_rank);
            float route_weight = 0.0f;
            if constexpr (kUsePowLU) {
                if (is_routed)
                    route_weight = buffer.input_topk_weights_buffer.get_base_ptr<float>()[
                        token_idx * kNumTopk + lane_idx];
            }
            // Without the post-expert norm, each slot waits for its own rank right before its load
            constexpr bool kWaitPerSlot = not kWithPostExpertNorm or kPostNormInCombine;
            const auto print_peers_timeout = [&]() {
                printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx);
            };
            bool is_lane_ready = not is_routed or ((known_ready_ranks & peer_rank_bit) != 0ull);
            const auto record_ready_ranks = [&]() {
                if constexpr (kNumRanks <= 32) {
                    known_ready_ranks |= __reduce_or_sync(
                        0xffffffff, is_lane_ready ? static_cast<uint32_t>(peer_rank_bit) : 0u);
                } else if constexpr (kNumRanks <= 64) {
                    const uint64_t ready_bit = is_lane_ready ? peer_rank_bit : 0ull;
                    known_ready_ranks |=
                        static_cast<uint64_t>(__reduce_or_sync(0xffffffff, static_cast<uint32_t>(ready_bit))) |
                        (static_cast<uint64_t>(__reduce_or_sync(0xffffffff, static_cast<uint32_t>(ready_bit >> 32))) << 32);
                }
            };
            const auto wait_slot_ready = [&](const uint32_t& slot_idx) {
                if ((__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx) & 1u)
                    return;
                comm::wait_until([&]() {
                    if (not is_lane_ready)
                        is_lane_ready = ptx::ld_acq_sys(peer_ready_ptr) == 0;
                    return (__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx & 1) != 0;
                }, print_peers_timeout);
                asm volatile("fence.proxy.async.global;" ::: "memory");
                record_ready_ranks();
            };
            if constexpr (not kWaitPerSlot) {
                if (not __all_sync(0xffffffff, is_lane_ready)) {
                    comm::wait_until([&]() {
                        if (not is_lane_ready)
                            is_lane_ready = ptx::ld_acq_sys(peer_ready_ptr) == 0;
                        return __all_sync(0xffffffff, is_lane_ready);
                    }, print_peers_timeout);
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    record_ready_ranks();
                }
            }

            // The RMS spans the full hidden dim, of which the L2 epilogue holds only
            // `BLOCK_N`, so it lands here -- and so must the top-k weight, which the
            // scale-invariant norm would otherwise erase.
            float slot_norm_scale = 1.0f;
            if constexpr (kFusedPostNormPartials) {
                // Lane `s` reads slot `s`'s total, already accumulated by the L2 tiles.
                const float my_topk_weight = lane_idx < kNumTopk ?
                    __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() +
                          token_idx * kNumTopk + lane_idx) : 0.0f;
                // Not `__ldg`: peers write this over NVLink, the read-only path is not coherent
                float sum_sq = 0.0f;
                if (lane_idx < kNumTopk and (total_mask >> lane_idx & 1))
                    sum_sq = *workspace.get_post_norm_sum_sq_ptr(token_idx, lane_idx);
                const float inv_rms = rsqrtf(sum_sq / static_cast<float>(kHidden) + kPostNormEps);
                slot_norm_scale = my_topk_weight * inv_rms;
                __syncwarp();
            } else if constexpr (kPostNormInCombine) {
                // Lane `s` keeps slot `s`'s top-k weight; the slot's inv_rms is applied once its row is loaded
                const float my_topk_weight = lane_idx < kNumTopk ?
                    __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() +
                          token_idx * kNumTopk + lane_idx) : 0.0f;
                slot_norm_scale = my_topk_weight;
            } else if constexpr (kWithPostExpertNorm) {
                const float my_topk_weight = lane_idx < kNumTopk ?
                    __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() +
                          token_idx * kNumTopk + lane_idx) : 0.0f;
                #pragma unroll 1
                for (uint32_t slot_idx = 0; slot_idx < kNumTopk; ++ slot_idx) {
                    // Warp-uniform: `total_mask` is a ballot result
                    if (not (total_mask >> slot_idx & 1))
                        continue;
                    const auto row_ptr = buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                         .get_data_buffer(token_idx).get_base_ptr<uint4>();
                    const uint8_t* sf_row_ptr = nullptr;
                    if constexpr (kUseFp8Combine)
                        sf_row_ptr = buffer.combine_sf_buffer.get_rank_buffer(slot_idx)
                                           .get_data_buffer(token_idx).get_base_ptr<uint8_t>();

                    float sum_sq = 0.0f;
                    #pragma unroll 4
                    for (uint32_t j = 0; j < kNumRowLoadUint4PerLane; ++ j) {
                        const uint32_t elem_idx = (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                        const uint4 raw = __ldg(row_ptr + j * 32 + lane_idx);
                        float values[kNumElemsPerLoadUint4];
                        if constexpr (kUseFp8Combine) {
                            const auto bytes = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumElemsPerLoadUint4; ++ k)
                                values[k] = static_cast<float>(bytes[k]);
                        } else {
                            const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&raw);
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumElemsPerLoadUint4 / 2; ++ k) {
                                const float2 pair = __bfloat1622float2(bf16_values[k]);
                                values[k * 2 + 0] = pair.x;
                                values[k * 2 + 1] = pair.y;
                            }
                        }

                        float partial = 0.0f;
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumElemsPerLoadUint4; ++ k) {
                            float value = values[k];
                            // Weight-first normalizes `w * x`, so `w` is inside the RMS
                            if constexpr (kPostNormHasWeight and kPostNormWeightFirst)
                                value *= __ldg(post_expert_norm_weight + elem_idx + k);
                            partial = __fmaf_rn(value, value, partial);
                        }
                        if constexpr (kUseFp8Combine) {
                            // All 16 elements share one SF, so it factors out of the square
                            const float sf = math::fast_pow2(
                                static_cast<int>(__ldg(sf_row_ptr + elem_idx / kCombineGranK)) - 127);
                            partial *= sf * sf;
                        }
                        sum_sq += partial;
                    }

                    const float inv_rms = rsqrtf(
                        math::warp_reduce_sum(sum_sq) / static_cast<float>(kHidden) + kPostNormEps);
                    if (lane_idx == slot_idx)
                        slot_norm_scale = my_topk_weight * inv_rms;
                }
            }

            // Stream B: FP8 path loads kNumChunkBytes / 2 per slot (FP8 = 1 byte/elem)
            // and reads a per-(slot, token, n_block) UE8M0 SF byte to dequant
            // on the fly. Output is BF16 either way → store byte count is
            // kNumChunkBytes regardless.
            constexpr uint32_t kNumLoadBytesPerChunk =
                kUseFp8Combine ? (kNumChunkBytes / 2) : kNumChunkBytes;
            constexpr uint32_t kNumLoadUint4PerLane =
                kUseFp8Combine ? (kNumUint4PerLane / 2) : kNumUint4PerLane;
            DG_STATIC_ASSERT(
                not kUseFp8Combine or (kNumUint4PerLane % 2 == 0 and kNumLoadUint4PerLane * 2 == kNumUint4PerLane),
                "FP8 combine requires an even BF16 uint4 count per lane (kHidden / kNumChunks divisible by 512)");
            // Per-uint4 load: BF16 → 8 BF16 = 4 float2 pairs.
            //                 FP8  → 16 FP8 = 8 float2 pairs (dequant'd).
            constexpr uint32_t kNumF32PairsPerLoadUint4 =
            kUseFp8Combine ? 8u : 4u;
            // Per-element offset in the chunk for SF lookup:
            //   sf_idx = (chunk * kNumLoadElemsPerChunk + elem_in_chunk) / 128
            constexpr uint32_t kNumLoadElemsPerChunk = kHidden / kNumChunks;

            // Process the chunk assigned by the upstream token-chunk scheduler.
            {
                const uint32_t chunk = chunk_idx;
                const uint32_t chunk_byte_offset = chunk * kNumLoadBytesPerChunk;

                // Move mask and load
                uint32_t mask = total_mask;
                const auto move_mask_and_load = [&](const uint32_t& i) -> int {
                    if (mask) {
                        // Shared slot goes first, then routed slots in top-k order
                        const uint32_t slot_idx = (mask >> kNumTopk) ? kNumTopk : __ffs(mask) - 1;
                        mask ^= 1 << slot_idx;
                        if constexpr (kWaitPerSlot)
                            wait_slot_ready(slot_idx);

                        // Load FP8 / BF16 chunk
                        if (cute::elect_one_sync()) {
                            const auto src_ptr = math::advance_ptr<uint8_t>(
                                buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                chunk_byte_offset);
                            ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumLoadBytesPerChunk);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumLoadBytesPerChunk);
                        }
                        __syncwarp();
                        return static_cast<int>(slot_idx);
                    }
                    return -1;
                };

                // Load the first selection
                int active_slot = move_mask_and_load(load_stage_idx);

                // Prefetch residual chunk(s) into L2 behind the first combine TMA load
                if constexpr (kWithResidual) {
                    if (cute::elect_one_sync()) {
                        const uint64_t res_byte_offset =
                            static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk * kNumChunkBytes;
                        ptx::prefetch_bulk_l2(
                            reinterpret_cast<const uint8_t*>(combine_epilogue.residual) + res_byte_offset, kNumChunkBytes);
                        if constexpr (kWithExtraResidual) {
                            ptx::prefetch_bulk_l2(
                                reinterpret_cast<const uint8_t*>(combine_epilogue.extra_residual) + res_byte_offset, kNumChunkBytes);
                        }
                    }
                }

                // Accumulate all top-k contributions for this chunk in float registers
                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                while (active_slot >= 0) {
                    // Prefetch next top-k into the buffer while current is being accumulated.
                    int next_slot = move_mask_and_load(load_stage_idx ^ 1);

                    // Wait for current slot's load.
                    combine_load_barriers[load_stage_idx]->wait(combine_phase);

                    float slot_scale = 1.0f;
                    if constexpr (kUsePowLU)
                        slot_scale = __shfl_sync(0xffffffff, route_weight, static_cast<uint32_t>(active_slot));
                    else if constexpr (kWithPostExpertNorm)
                        slot_scale = __shfl_sync(0xffffffff, slot_norm_scale,
                                                 static_cast<uint32_t>(active_slot));
                    if constexpr (kPostNormInCombine) {
                        // Row sum of squares (weight-first: of `w * x`)
                        float2 sum_sq2[2] = {};
                        #pragma unroll 2
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                            const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                            const auto words = reinterpret_cast<const uint32_t*>(&uint4_values);
                            float4 w4[2];
                            if constexpr (kPostNormHasWeight and kPostNormWeightFirst)
                                w4[0] = load_norm_w(j, 0), w4[1] = load_norm_w(j, 1);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                                float2 v = make_float2(__uint_as_float(words[l] << 16), __uint_as_float(words[l] & 0xffff0000u));
                                if constexpr (kPostNormHasWeight and kPostNormWeightFirst) {
                                    const float4& w = w4[l / 2];
                                    v = __fmul2_rn(v, l % 2 == 0 ? make_float2(w.x, w.y) : make_float2(w.z, w.w));
                                }
                                sum_sq2[l % 2] = __ffma2_rn(v, v, sum_sq2[l % 2]);
                            }
                        }
                        const float sum_sq = math::warp_reduce_sum((sum_sq2[0].x + sum_sq2[0].y) + (sum_sq2[1].x + sum_sq2[1].y));
                        slot_scale *= rsqrtf(sum_sq / static_cast<float>(kHidden) + kPostNormEps);
                    }

                    if constexpr (kUseFp8Combine) {
                        // Per-slot SF base for this token.
                        const uint8_t* sf_token_ptr =
                            buffer.combine_sf_buffer.get_rank_buffer(static_cast<uint32_t>(active_slot))
                                              .get_data_buffer(token_idx).get_base_ptr<uint8_t>();
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                            const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                            // SF for the 16 elements at offset (chunk_elem_offset + (j*32 + lane)*16);
                            // since 16 < 128, all 16 elements share a single SF byte.
                            const uint32_t sf_idx =
                                (chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * 16) / kCombineGranK;
                            const uint8_t sf_byte = __ldg(sf_token_ptr + sf_idx);
                            float sf = math::fast_pow2(static_cast<int>(sf_byte) - 127);
                            if constexpr (kWithPostExpertNorm)
                                sf *= slot_scale;
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(&uint4_values);
                            #pragma unroll
                            for (uint32_t l = 0; l < 4; ++ l) {
                                // Each uint32 = 4 FP8 = 2 FP8x2 — convert via FP16 intermediate.
                                uint32_t f16_lo, f16_hi;
                                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;"
                                             : "=r"(f16_lo) : "h"(uint16_t(w[l] & 0xFFFFu)));
                                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;"
                                             : "=r"(f16_hi) : "h"(uint16_t(w[l] >> 16)));
                                float vlx, vly, vhx, vhy;
                                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vlx) : "h"(uint16_t(f16_lo & 0xFFFFu)));
                                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vly) : "h"(uint16_t(f16_lo >> 16)));
                                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vhx) : "h"(uint16_t(f16_hi & 0xFFFFu)));
                                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vhy) : "h"(uint16_t(f16_hi >> 16)));
                                auto& acc_lo = reduced[j * kNumF32PairsPerLoadUint4 + l * 2 + 0];
                                auto& acc_hi = reduced[j * kNumF32PairsPerLoadUint4 + l * 2 + 1];
                                acc_lo.x = __fmaf_rn(vlx, sf, acc_lo.x);
                                acc_lo.y = __fmaf_rn(vly, sf, acc_lo.y);
                                acc_hi.x = __fmaf_rn(vhx, sf, acc_hi.x);
                                acc_hi.y = __fmaf_rn(vhy, sf, acc_hi.y);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                            const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                            const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                                auto& acc = reduced[j * kNumElemsPerUint4 + l];
                                if constexpr (kUsePowLU) {
                                    acc = __fadd2_rn(acc, __fmul2_rn(__bfloat1622float2(bf16_values[l]), {slot_scale, slot_scale}));
                                } else if constexpr (kWithPostExpertNorm) {
                                    const uint32_t word = reinterpret_cast<const uint32_t*>(&uint4_values)[l];
                                    const float2 pair = make_float2(__uint_as_float(word << 16), __uint_as_float(word & 0xffff0000u));
                                    acc = __ffma2_rn(pair, make_float2(slot_scale, slot_scale), acc);
                                } else {
                                    ptx::accumulate(acc, bf16_values[l]);
                                }
                            }
                        }
                    }
                    cutlass::arch::fence_view_async_shared();
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                    active_slot = next_slot;
                }

                // Both norm forms reduce to `w * sum_k(inv_rms_k * topk_weight_k * x_k)`.
                if constexpr (kPostNormHasWeight and kPostNormInCombine) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                        #pragma unroll
                        for (uint32_t h = 0; h < 2; ++ h) {
                            const float4 w4 = load_norm_w(j, h);
                            auto& acc = reduced[j * kNumF32PairsPerLoadUint4 + h * 2];
                            acc = __fmul2_rn(acc, make_float2(w4.x, w4.y));
                            (&acc)[1] = __fmul2_rn((&acc)[1], make_float2(w4.z, w4.w));
                        }
                    }
                } else if constexpr (kPostNormHasWeight and not kPostNormPerExpertWeight) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                        const uint32_t base_elem_idx = chunk * kNumLoadElemsPerChunk +
                                                       (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumF32PairsPerLoadUint4; ++ l) {
                            auto& acc = reduced[j * kNumF32PairsPerLoadUint4 + l];
                            acc = __fmul2_rn(acc, __ldg(reinterpret_cast<const float2*>(
                                post_expert_norm_weight + base_elem_idx + l * 2)));
                        }
                    }
                }

                // Optional fused residual add (+ optional extra_residual), residual_out store, and sum_sq accumulation
                float2 sum_sq_acc[4] = {};
                if constexpr (kWithResidual) {
                    const uint64_t res_byte_offset =
                        static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk * kNumChunkBytes;
                    const auto res_chunk_ptr =
                        reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(combine_epilogue.residual) + res_byte_offset);
                    const auto extra_chunk_ptr = kWithExtraResidual ?
                        reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(combine_epilogue.extra_residual) + res_byte_offset) : nullptr;
                    const auto res_out_chunk_ptr = kWriteResidualOut ?
                        math::advance_ptr<uint4>(combine_epilogue.residual_out, res_byte_offset) : nullptr;
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                        const uint32_t vec_idx = j * 32 + lane_idx;
                        const uint4 res_u4 = __ldg(res_chunk_ptr + vec_idx);
                        const auto res_bf16 = reinterpret_cast<const nv_bfloat162*>(&res_u4);
                        uint4 extra_u4;
                        const nv_bfloat162* extra_bf16 = nullptr;
                        if constexpr (kWithExtraResidual) {
                            extra_u4 = __ldg(extra_chunk_ptr + vec_idx);
                            extra_bf16 = reinterpret_cast<const nv_bfloat162*>(&extra_u4);
                        }
                        uint4 res_out_u4;
                        auto res_out_bf16 = reinterpret_cast<nv_bfloat162*>(&res_out_u4);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                            auto& acc = reduced[j * kNumElemsPerUint4 + l];
                            acc = ptx::cvt_bf16x2_to_fp32x2(__float22bfloat162_rn(acc));
                            if constexpr (kWithExtraResidual) {
                                const float2 extra_f2 = ptx::cvt_bf16x2_to_fp32x2(extra_bf16[l]);
                                acc = ptx::cvt_bf16x2_to_fp32x2(__float22bfloat162_rn(__fadd2_rn(acc, extra_f2)));
                            }
                            const float2 res_f2 = ptx::cvt_bf16x2_to_fp32x2(res_bf16[l]);
                            acc = __fadd2_rn(acc, res_f2);
                            if constexpr (kWriteResidualOut)
                                res_out_bf16[l] = __float22bfloat162_rn(acc);
                            if constexpr (kWithRMSNorm)
                                sum_sq_acc[l] = __ffma2_rn(acc, acc, sum_sq_acc[l]);
                        }
                        if constexpr (kWriteResidualOut)
                            ptx::st_evict_first(res_out_chunk_ptr + vec_idx, res_out_u4);
                    }
                }

                float inv_rms = 1.0f;
                if constexpr (kWithRMSNorm) {
                    if constexpr (not kWithResidual) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumLoadUint4PerLane * kNumF32PairsPerLoadUint4; ++ i) {
                            if constexpr (not kIsOutputFP32)
                                reduced[i] = ptx::cvt_bf16x2_to_fp32x2(__float22bfloat162_rn(reduced[i]));
                            sum_sq_acc[i & 3] = __ffma2_rn(reduced[i], reduced[i], sum_sq_acc[i & 3]);
                        }
                    }
                    const auto sum_01 = __fadd2_rn(sum_sq_acc[0], sum_sq_acc[1]);
                    const auto sum_23 = __fadd2_rn(sum_sq_acc[2], sum_sq_acc[3]);
                    const auto sum_all = __fadd2_rn(sum_01, sum_23);
                    float sum_sq = math::warp_reduce_sum(sum_all.x + sum_all.y);
                    if constexpr (kNumChunks == 2) {
                        // The next token's barrier orders the partner's read before this stage is rewritten
                        const auto stage = rms_sum_sq + rms_stage_idx * kNumEpilogueWarps;
                        if (lane_idx == 0)
                            ptx::st_shared(stage + epilogue_warp_idx, sum_sq);
                        ptx::sync_unaligned(64, kRMSNormBarrierStartIdx + epilogue_warp_idx / 2);
                        sum_sq += ptx::ld_shared(stage + (epilogue_warp_idx ^ 1));
                        rms_stage_idx ^= 1;
                    } else if constexpr (kNumChunks == 4) {
                        const auto stage = rms_sum_sq + rms_stage_idx * kNumEpilogueWarps;
                        if (lane_idx == 0)
                            ptx::st_shared(stage + epilogue_warp_idx, sum_sq);
                        ptx::sync_unaligned(128, kRMSNormBarrierStartIdx + epilogue_warp_idx / 4);
                        #pragma unroll
                        for (uint32_t peer = 1; peer < 4; ++ peer)
                            sum_sq += ptx::ld_shared(stage + (epilogue_warp_idx ^ peer));
                        rms_stage_idx ^= 1;
                    }
                    inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHidden)) + combine_epilogue.rms_eps);
                    const auto inv_rms2 = make_float2(inv_rms, inv_rms);
                    const auto w_offset2 = make_float2(combine_epilogue.rms_weight_offset, combine_epilogue.rms_weight_offset);
                    if constexpr (kDirectRMSWeightLoad) {
                        const auto rms_w_chunk_ptr =
                            reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(combine_epilogue.rms_weights) + chunk * kNumChunkBytes);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                            const uint4 w_u4 = __ldg(rms_w_chunk_ptr + j * 32 + lane_idx);
                            const auto w_bf16 = reinterpret_cast<const nv_bfloat162*>(&w_u4);
                            if constexpr (kIsOutputMXFP8) {
                                uint4 staged_u4;
                                auto staged_bf16 = reinterpret_cast<nv_bfloat162*>(&staged_u4);
                                #pragma unroll
                                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                                    const float2 w = __fadd2_rn(ptx::cvt_bf16x2_to_fp32x2(w_bf16[l]), w_offset2);
                                    auto& acc = reduced[j * kNumElemsPerUint4 + l];
                                    acc = __fmul2_rn(__fmul2_rn(acc, inv_rms2), w);
                                    staged_bf16[l] = __float22bfloat162_rn(acc);
                                }
                                combine_load_buffer[0][j * 32 + lane_idx] = staged_u4;
                            } else {
                                #pragma unroll
                                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                                    const float2 w = __fadd2_rn(ptx::cvt_bf16x2_to_fp32x2(w_bf16[l]), w_offset2);
                                    auto& acc = reduced[j * kNumElemsPerUint4 + l];
                                    acc = __fmul2_rn(__fmul2_rn(acc, inv_rms2), w);
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                            const uint32_t base_elem_idx = chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumF32PairsPerLoadUint4; ++ l) {
                                const auto w = ptx::ld_shared(reinterpret_cast<const float2*>(smem_rms_weights + base_elem_idx + l * 2));
                                auto& acc = reduced[j * kNumF32PairsPerLoadUint4 + l];
                                acc = __fmul2_rn(__fmul2_rn(acc, inv_rms2), w);
                            }
                        }
                    }
                }

                // MXFP8 `y` (1x32 UE8M0 scales): quantize BF16 staged in `combine_load_buffer[0]`
                if constexpr (kIsOutputMXFP8) {
                    if constexpr (not kWithRMSNorm) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                            uint4 staged_u4;
                            auto staged_bf16 = reinterpret_cast<nv_bfloat162*>(&staged_u4);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                                staged_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);
                            combine_load_buffer[0][j * 32 + lane_idx] = staged_u4;
                        }
                    }
                    const auto y_u64_chunk_ptr =
                        reinterpret_cast<uint64_t*>(y) +
                        static_cast<uint64_t>(token_idx) * (kHidden / 8) +
                        chunk * (kNumLoadElemsPerChunk / 8);
                    const uint32_t sf_stride = combine_epilogue.y_sf_stride_i32;
                    const bool is_swizzled = combine_epilogue.y_sf_swizzled;
                    const uint32_t sf_base = is_swizzled ?
                        ((token_idx >> 7) * sf_stride + chunk * (kNumLoadElemsPerChunk / 128)) * 128u +
                        (token_idx & 31u) * 4u + ((token_idx >> 5) & 3u) :
                        chunk * (kNumLoadElemsPerChunk / 128) * sf_stride + token_idx;
                    const uint32_t sf_step = is_swizzled ? 128u : sf_stride;
                    const uint32_t lane_sf_off = (lane_idx >> 4) * sf_step;
                    #pragma unroll 1
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                        const uint4 v_u4 = combine_load_buffer[0][j * 32 + lane_idx];
                        const auto v_bf16 = reinterpret_cast<const nv_bfloat162*>(&v_u4);
                        const float2 r0 = ptx::cvt_bf16x2_to_fp32x2(v_bf16[0]);
                        const float2 r1 = ptx::cvt_bf16x2_to_fp32x2(v_bf16[1]);
                        const float2 r2 = ptx::cvt_bf16x2_to_fp32x2(v_bf16[2]);
                        const float2 r3 = ptx::cvt_bf16x2_to_fp32x2(v_bf16[3]);
                        float local_max = fmaxf(
                            fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r1.x), fabsf(r1.y))),
                            fmaxf(fmaxf(fabsf(r2.x), fabsf(r2.y)), fmaxf(fabsf(r3.x), fabsf(r3.y))));
                        float amax = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, 1e-10f);
                        const uint32_t u = __float_as_uint(amax * (1.0f / 448.0f));
                        const int32_t sf_exp = static_cast<int32_t>((u >> 23) & 0xFFu) + ((u & 0x7FFFFFu) != 0);
                        const uint32_t sf_byte = static_cast<uint8_t>(sf_exp);
                        const float qs = __uint_as_float((254 - sf_exp) << 23);
                        uint16_t h0, h1, h2, h3;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h0) : "f"(r0.x * qs), "f"(r0.y * qs));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h1) : "f"(r1.x * qs), "f"(r1.y * qs));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h2) : "f"(r2.x * qs), "f"(r2.y * qs));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h3) : "f"(r3.x * qs), "f"(r3.y * qs));
                        const uint32_t lo = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                        const uint32_t hi = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
                        y_u64_chunk_ptr[j * 32 + lane_idx] =
                            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                        const uint32_t s1 = __shfl_down_sync(0xffffffffu, sf_byte, 4);
                        const uint32_t s2 = __shfl_down_sync(0xffffffffu, sf_byte, 8);
                        const uint32_t s3 = __shfl_down_sync(0xffffffffu, sf_byte, 12);
                        if ((lane_idx & 15u) == 0u) {
                            combine_epilogue.y_sf[sf_base + lane_sf_off + j * 2u * sf_step] = static_cast<int32_t>(
                                sf_byte | (s1 << 8) | (s2 << 16) | (s3 << 24));
                        }
                    }
                    // Order generic smem staging stores/loads to combine_load_buffer[0] before next token's TMA load
                    cutlass::arch::fence_view_async_shared();
                    __syncwarp();
                    continue;
                }

                // FP32 `y`: every lane stores its own contiguous elements
                if constexpr (kIsOutputFP32) {
                    const auto y_row = reinterpret_cast<float*>(y) + static_cast<uint64_t>(token_idx) * kHidden;
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                        const uint32_t base_elem_idx = chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumF32PairsPerLoadUint4; l += 4) {
                            const auto v = reduced + j * kNumF32PairsPerLoadUint4 + l;
                            ptx::st_evict_first(y_row + base_elem_idx + l * 2, v[0], v[1], v[2], v[3]);
                        }
                    }
                    continue;
                }

                // Cast & write directly via coalesced global stores (or broadcast over NVLink to every rank's gathered `y`)
                const auto y_chunk_ptr = kBroadcastY ?
                    math::advance_ptr<uint4>(
                        y, (static_cast<uint64_t>(sym_buffer.rank_idx) * num_tokens + token_idx) * kNumHiddenBytes + chunk * kNumChunkBytes) :
                    math::advance_ptr<uint4>(
                        y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk * kNumChunkBytes);
                const auto store_bf16_uint4 = [&](const uint32_t& dst_idx, const uint4& value) {
                    if constexpr (kBroadcastY) {
                        #pragma unroll
                        for (uint32_t r = 0; r < kNumRanks; ++ r)
                            *sym_buffer.map(y_chunk_ptr + dst_idx, (sym_buffer.rank_idx + r) % kNumRanks) = value;
                    } else {
                        ptx::st_evict_first(y_chunk_ptr + dst_idx, value);
                    }
                };
                if constexpr (kUseFp8Combine) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                        uint4 lo, hi;
                        auto lo_bf = reinterpret_cast<nv_bfloat162*>(&lo);
                        auto hi_bf = reinterpret_cast<nv_bfloat162*>(&hi);
                        #pragma unroll
                        for (uint32_t l = 0; l < 4; ++ l) {
                            lo_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + l]);
                            hi_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + 4 + l]);
                        }
                        if constexpr (kStageFp8Broadcast) {
                            ptx::st_shared(combine_store_buffer + (j * 32 + lane_idx) * 2, lo.x, lo.y, lo.z, lo.w);
                            ptx::st_shared(combine_store_buffer + (j * 32 + lane_idx) * 2 + 1, hi.x, hi.y, hi.z, hi.w);
                        } else {
                            store_bf16_uint4((j * 32 + lane_idx) * 2, lo);
                            store_bf16_uint4((j * 32 + lane_idx) * 2 + 1, hi);
                        }
                    }
                } else {
                    const auto cast_uint4 = [&](const uint32_t& j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);
                        return casted;
                    };
                    if constexpr (kBroadcastY and kNumUint4PerLane <= 8) {
                        uint4 casted[kNumUint4PerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++ j)
                            casted[j] = cast_uint4(j);
                        #pragma unroll
                        for (uint32_t r = 0; r < kNumRanks; ++ r) {
                            const uint32_t peer = (sym_buffer.rank_idx + r) % kNumRanks;
                            #pragma unroll
                            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j)
                                *sym_buffer.map(y_chunk_ptr + j * 32 + lane_idx, peer) = casted[j];
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++ j)
                            store_bf16_uint4(j * 32 + lane_idx, cast_uint4(j));
                    }
                }
                __syncwarp();
                if constexpr (kStageFp8Broadcast) {
                    #pragma unroll
                    for (uint32_t j = lane_idx; j < kNumChunkUint4; j += 32)
                        store_bf16_uint4(j, ptx::ld_shared(combine_store_buffer + j));
                    __syncwarp();
                }
            }
        }
        }

        if constexpr (kBroadcastY) {
            // All this rank's broadcast rows are written after the fence and grid sync; then tag every peer
            // and wait until every peer has tagged this rank, so `y` is complete when the kernel finishes
            __threadfence_system();
            comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
                workspace, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );
            if (sm_idx == 0 and epilogue_thread_idx < kNumRanks) {
                ptx::red_add_rel_sys(sym_buffer.map(workspace.get_output_ready_count_ptr(sym_buffer.rank_idx), epilogue_thread_idx), uint64_t(1));
                const auto ready_ptr = workspace.get_output_ready_count_ptr(epilogue_thread_idx);
                comm::wait_until([&]() { return ptx::ld_acq_sys(ready_ptr) == 0; },
                                 [&]() { printf("DeepGEMM broadcast output timeout: rank=%u, peer=%u\n", sym_buffer.rank_idx, epilogue_thread_idx); });
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm
