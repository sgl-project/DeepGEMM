#pragma once

#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_types.h>

#include <deep_gemm/common/math.cuh>

namespace deep_gemm::layout::mega_gate {

static constexpr uint32_t BLOCK_K = 64;
static constexpr uint32_t kSwizzleMode = 128;
static constexpr uint32_t kSm90BlockTokens = 64;
static constexpr uint32_t kNumNonEpilogueThreads = 128;
static constexpr uint32_t kNumEpilogueStages = 2;
static constexpr uint32_t kNumMaxBlockTokens = 256;
static constexpr uint32_t kExpertAlignment = 128;
static constexpr uint32_t kSharedMemoryAlignment = 1024;

static constexpr uint32_t kNumMinBlockTokens = 16;
static constexpr uint32_t kNumMaxTokens = 1u << 20;
static constexpr uint32_t kNumMaxTokenBlocks = math::constexpr_ceil_div(kNumMaxTokens, kNumMinBlockTokens);

static constexpr uint32_t kScoreBarrierLineBytes = 128;
static constexpr uint32_t kNumMaxLogicalCtas = 64;
// SM90 may use 96 producer CTAs; keep one epoch stride across all its shapes.
static constexpr uint32_t kSm90NumMaxLogicalCtas = 128;
static constexpr uint32_t kNumMaxMetadataCacheBytes = 4 * 1024;

// Top-k geometry: each lane holds `kNumExpertsPerLaneVector` consecutive experts of every 128-expert wave
static constexpr uint32_t kNumExpertsPerLaneVector = 4;
static constexpr uint32_t kNumExpertsPerWave = 32 * kNumExpertsPerLaneVector;
DG_STATIC_ASSERT(kNumExpertsPerWave == kExpertAlignment, "Expert waves must match the expert alignment");

struct RoutingArgs {
    const int* to_physical_map;
    const int* logical_count;
    int64_t* topk_idx;
    int64_t* unmapped_topk_idx;
    float* topk_weights;
    int64_t unmapped_topk_idx_stride;
    uint32_t num_routed_experts;
    uint32_t num_shared_experts;
    uint32_t num_duplicate_experts;
    uint32_t rank_idx;
    float routed_scaling_factor;
};

// Shared by the SM90 launch heuristic and device-side register redistribution.
struct Sm90RegisterBudget {
    static constexpr uint32_t kRegistersPerSm = 65536;
    static constexpr uint32_t kWarpgroupThreads = 128;
    static constexpr uint32_t kAllocationAlignment = 8;
    static constexpr uint32_t kMma = 192;
    static constexpr uint32_t kTma = 32;
    static constexpr uint32_t kRouter = 128;
    static constexpr uint32_t kMaxMmaN = 256;
    static constexpr uint32_t kMmaOperandRegisters = 2 * sizeof(uint64_t) / sizeof(uint32_t) + 1;

    static constexpr uint32_t entry(const uint32_t threads) {
        return kRegistersPerSm / threads / kAllocationAlignment * kAllocationAlignment;
    }
};

// Two math warpgroups own one M64 each and share the same N96 weights.
// The FP32 output tile has its own shared allocation until the TMA store ends.
struct Sm90PrefillTile {
    static constexpr uint32_t kTokens = 128;
    static constexpr uint32_t kExperts = 96;
    static constexpr uint32_t kHidden = BLOCK_K;
    static constexpr uint32_t kMaxTopK = 8;
    static constexpr uint32_t kMathWarpgroups = 2;
    static constexpr uint32_t kMathRegisters = 192;
    static constexpr uint32_t kFusedMathRegisters = 128;
    static constexpr uint32_t kQuantRegisters = 56;
    static constexpr uint32_t kSharedQuantRegisters = 72;
    static constexpr uint32_t kLoaderRegisters = 48;
    // Amortize a shared pipeline's startup with at least two SF128 pairs/WG.
    static constexpr uint32_t kMinSharedPairsPerWarpgroup = 2;
    static constexpr uint32_t kRouterRegisters = 64;
    static constexpr uint32_t kQuantVectorElements = 32;
    static constexpr uint32_t kSharedCapacityBytes = 232448;
    static constexpr uint32_t kStaticSharedBytes = 1024;
    static constexpr uint32_t kFusedSharedBudgetBytes = 200 * 1024;
    static constexpr uint32_t kOutputBytes = kTokens * kExperts * sizeof(float);
    static constexpr uint32_t kStageBytes = (kTokens + kExperts) * kHidden * sizeof(cutlass::bfloat16_t);
    static constexpr uint32_t kStages = (kSharedCapacityBytes - kStaticSharedBytes) / kStageBytes;
    static constexpr uint32_t kFusedStages = (kFusedSharedBudgetBytes - kOutputBytes) / kStageBytes;
};

enum class ScoringType : uint32_t {
    Sigmoid = 0,
    SqrtSoftplus = 1,
    Identity = 3,
};

// Bias, image bias and logical count share the 4 KiB cache in that order, the count only when it fits
CUTLASS_HOST_DEVICE constexpr bool caches_logical_count(const uint32_t num_routed_experts, const bool has_bias,
                                                        const bool has_image_token_mask, const bool has_physical_map) {
    const auto num_bias_cache_bytes = num_routed_experts * ((has_bias ? 1u : 0u) + (has_image_token_mask ? 1u : 0u)) *
                                      static_cast<uint32_t>(sizeof(float));
    return has_physical_map and num_bias_cache_bytes + num_routed_experts * static_cast<uint32_t>(sizeof(int)) <= kNumMaxMetadataCacheBytes;
}

// Wave-parallel ranking exchanges the biased and the unbiased scores of a token between its warps
CUTLASS_HOST_DEVICE constexpr uint32_t get_num_wave_exchange_bytes(const uint32_t num_routed_experts) {
    return 2 * num_routed_experts * static_cast<uint32_t>(sizeof(float));
}

static constexpr uint32_t kNumMaxStages = 32;

// Fixed SMEM header, followed by `num_stages` x stages then `num_stages` weight stages (runtime strides).
// The weight stages hold the wave exchange once the token block of the CTA is computed
struct SharedStorage {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    alignas(Barrier) Barrier full_barriers[kNumMaxStages];
    alignas(Barrier) Barrier empty_barriers[kNumMaxStages];
    alignas(Barrier) Barrier tmem_full_barriers[kNumEpilogueStages];
    alignas(Barrier) Barrier tmem_empty_barriers[kNumEpilogueStages];
    alignas(uint32_t) uint32_t tmem_ptr;
    alignas(4 * sizeof(float)) float metadata_cache[kNumMaxMetadataCacheBytes / sizeof(float)];
};

static constexpr uint32_t kStageDataOffset = math::constexpr_align(static_cast<uint32_t>(sizeof(SharedStorage)), kSharedMemoryAlignment);

CUTLASS_DEVICE cutlass::bfloat16_t* get_x_stage_ptr(uint8_t* smem_buffer, const uint32_t& stage_idx, const uint32_t& x_stage_bytes) {
    return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + kStageDataOffset + stage_idx * x_stage_bytes);
}

CUTLASS_DEVICE cutlass::bfloat16_t* get_weight_stage_ptr(uint8_t* smem_buffer, const uint32_t& stage_idx, const uint32_t& num_stages,
                                                         const uint32_t& x_stage_bytes, const uint32_t& w_stage_bytes) {
    return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + kStageDataOffset + num_stages * x_stage_bytes + stage_idx * w_stage_bytes);
}

CUTLASS_DEVICE float* get_wave_exchange_ptr(uint8_t* smem_buffer, const uint32_t& num_stages, const uint32_t& x_stage_bytes,
                                            const uint32_t& token_slot_idx, const uint32_t& num_routed_experts) {
    return reinterpret_cast<float*>(smem_buffer + kStageDataOffset + num_stages * x_stage_bytes +
                                    token_slot_idx * get_num_wave_exchange_bytes(num_routed_experts));
}

// View over global score scratch: [num_token_blocks * block_tokens, kNumSplits, kNumExperts]
template <uint32_t kNumSplits = 0, uint32_t kNumExperts = 0>
struct Workspace {
    static constexpr uint32_t kTokenStride = kNumSplits * kNumExperts;

    void* gmem_scratch;
    void* gmem_score_barriers;

    CUTLASS_HOST_DEVICE
    Workspace(void* gmem_scratch, void* gmem_score_barriers):
        gmem_scratch(gmem_scratch), gmem_score_barriers(gmem_score_barriers) {}

    CUTLASS_HOST_DEVICE
    static constexpr uint64_t get_num_scratch_bytes(const uint32_t num_token_blocks,
                                                    const uint32_t num_splits,
                                                    const uint32_t block_tokens,
                                                    const uint32_t num_experts) {
        return static_cast<uint64_t>(num_token_blocks) * num_splits * block_tokens * num_experts * sizeof(float);
    }

    CUTLASS_HOST_DEVICE
    float* get_score_ptr(const uint32_t token_idx, const uint32_t split_idx = 0) const {
        return reinterpret_cast<float*>(gmem_scratch) +
               static_cast<uint64_t>(token_idx) * kTokenStride + split_idx * kNumExperts;
    }

    CUTLASS_HOST_DEVICE uint64_t* get_score_barrier_ptr(const uint32_t token_block_idx) const {
        return reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(gmem_score_barriers) +
                                           token_block_idx * kScoreBarrierLineBytes);
    }
};

// View over global score scratch: [num_token_blocks, kNumSplits, kBlockTokens, kNumExperts]
template <uint32_t kNumSplits = 0, uint32_t kBlockTokens = 0, uint32_t kNumExperts = 0>
struct SM90Workspace {
    void* gmem_scratch;
    void* gmem_score_barriers;

    CUTLASS_HOST_DEVICE
    SM90Workspace(void* gmem_scratch, void* gmem_score_barriers):
        gmem_scratch(gmem_scratch), gmem_score_barriers(gmem_score_barriers) {}

    CUTLASS_HOST_DEVICE
    static constexpr uint64_t get_num_scratch_bytes(const uint32_t num_token_blocks,
                                                    const uint32_t num_splits,
                                                    const uint32_t block_tokens,
                                                    const uint32_t num_experts) {
        return static_cast<uint64_t>(num_token_blocks) * num_splits * block_tokens * num_experts * sizeof(float);
    }

    CUTLASS_HOST_DEVICE
    float* get_score_ptr(const uint32_t token_block_idx, const uint32_t split_idx = 0) const {
        return reinterpret_cast<float*>(gmem_scratch) +
               (static_cast<uint64_t>(token_block_idx) * kNumSplits + split_idx) * kBlockTokens * kNumExperts;
    }

    CUTLASS_HOST_DEVICE uint64_t* get_score_barrier_ptr(const uint32_t token_block_idx) const {
        return reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(gmem_score_barriers) +
                                           token_block_idx * kScoreBarrierLineBytes);
    }
};


} // namespace deep_gemm::layout::mega_gate
