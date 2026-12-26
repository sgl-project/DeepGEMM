#pragma once
// SM90 FP8/FP4 MegaMoE configuration and shape selection.

#include <format>
#include <optional>

#include <deep_jit/utils/env.hpp>

#include "common.hpp"
#include "runtime.hpp"
#include "../../utils/math.hpp"

#include <deep_gemm/layout/sm90_fp8_fp4_mega_moe.cuh>

namespace deep_gemm {

// ============================================================================
// SM90 (Hopper) MegaMoE configuration
// ----------------------------------------------------------------------------
// SM90 differs from SM100 in:
//   - No tensor memory (TMEM): WGMMA accumulators live in registers.
//   - Packed MXFP4 and NVFP4 weights are decoded to FP8 before WGMMA.
//   - No 2-CTA cluster MMA: TMA multicast cluster=2 may still be used.
//   - Activation SF is float, not UE8M0 int: L1 input uses per-128 K and the
//     fused L1 epilogue writes L2 activation SF at per-128 or per-64 K granularity (the buffer's l2_act_sf_gran_k).
// The kernel implementation is in `deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh`.
// ============================================================================

struct MegaMoESM90FP8FP4Config {
    int block_m, block_n, block_k;
    int cluster_size;
    int num_max_pool_tokens;
    int num_task_pool_tokens;
    int num_padded_sf_pool_tokens;
    int num_ring_tokens;
    int swizzle_acts_mode, swizzle_weights_mode;
    int num_experts_per_wave;
    int num_stages, smem_size;
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;
    bool half_l2_cd;
    bool multicast_on_b;
    // > 0: L2 tiles interleaved into the L1 phase at this lag (units of kSM90FP8FP4LagUnitM m-blocks, encoded lag + 1000 x group); 0: wave schedule
    int l2_lag_units;
    // L2 BF16 staging passes (0 = derived from half_l2_cd; 4 = quarter-width buffer)
    int l2_cd_passes;
    // L2 BF16 staging on the quarter-width buffer: 0 = column passes, 2 = row passes, 4 = row passes through stmatrix
    int l2_stage_mode;
    // 1: combine the tokens whose experts have all published their done flag while waiting in the pre-combine barrier (needs hidden >= 512 x topk); 0: barrier, then combine
    int early_combine;
    // pull arrivals published per gpu-scope release fence (1 = one red.release per row; N > 1 ramps 1, 2, 4, ... every 8 rows of a warp)
    int pull_publish_batch;
    // Packed FP4 uses B and SFB stages plus two expanded tiles. Preexpanded B needs neither SFB nor scratch tiles.
    bool fp4_weights;
    // FP4 expanded-B tiles (kernel kMXFP4ExpandedBuffers): 2 overlaps the next k-block's decode with the current WGMMA
    int mxfp4_expanded_buffers;
    // FP4 decode mode: 0 disabled, 1..2 row-major, 3..7 tiled (3 split-M,
    // 4 register-A swapAB, 5 = 4 plus the N24 bucket, 6 = 5 plus the N48 bucket, 7 = 6 plus the N40 bucket); see the kernel template parameter
    int mxfp4_decode_mode;
    // Split-N hybrid swapAB mainloop. Split-M selects swap tails separately.
    bool mxfp4_swap_ab;
    // MXFP4 small-B split-K (kernel kSplitKMaxTokens): 0 = off, else the per-expert token bound under which the kernel splits K
    int split_k_max_tokens;
    // split-K: K range of half 1 in sixteenths (kernel kSplitKHalf1Sixteenths; 8 = even split)
    int split_k_half1_sixteenths;
    bool mxfp4_preexpanded;
    bool nvfp4_weights;

    friend std::ostream& operator << (std::ostream& os, const MegaMoESM90FP8FP4Config& config) {
        os << "MegaMoESM90FP8FP4Config("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", cluster_size=" << config.cluster_size
           << ", num_max_pool_tokens=" << config.num_max_pool_tokens
           << ", num_task_pool_tokens=" << config.num_task_pool_tokens
           << ", num_padded_sf_pool_tokens=" << config.num_padded_sf_pool_tokens
           << ", num_ring_tokens=" << config.num_ring_tokens
           << ", swizzle_acts_mode=" << config.swizzle_acts_mode << ", swizzle_weights_mode=" << config.swizzle_weights_mode
           << ", num_experts_per_wave=" << config.num_experts_per_wave
           << ", num_stages=" << config.num_stages << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads
           << ", half_l2_cd=" << config.half_l2_cd << ", l2_cd_passes=" << config.l2_cd_passes
           << ", multicast_on_b=" << config.multicast_on_b
           << ", l2_lag_units=" << config.l2_lag_units
           << ", l2_stage_mode=" << config.l2_stage_mode
           << ", early_combine=" << config.early_combine
           << ", pull_publish_batch=" << config.pull_publish_batch
           << ", mxfp4_preexpanded=" << config.mxfp4_preexpanded
           << ", fp4_weights=" << config.fp4_weights
           << ", nvfp4_weights=" << config.nvfp4_weights
           << ", mxfp4_expanded_buffers=" << config.mxfp4_expanded_buffers
           << ", mxfp4_decode_mode=" << config.mxfp4_decode_mode
           << ", mxfp4_swap_ab=" << config.mxfp4_swap_ab << ", split_k_max_tokens=" << config.split_k_max_tokens
           << ", split_k_half1_sixteenths=" << config.split_k_half1_sixteenths << ")";
        return os;
    }
};

// L2-lag schedule constants (schedule selection: `get_buffer_schedule_sm90_fp8_fp4` below)
static constexpr int kSm90FP8FP4AutoLagMinTokens = 1024;
static constexpr double kSm90FP8FP4AutoLagFraction = 0.45;
static constexpr int kSm90FP8FP4AutoLagGroup = 4;
static constexpr int kSm90FP8FP4AutoLagMinUnits = 8;
static constexpr int kSm90FP8FP4AutoLagMaxUnits = 64;
static constexpr int kSm90FP8FP4LagRingMargin = 4;

static int get_auto_late_lag_sm90_fp8_fp4(const int& num_max_tokens_per_rank, const int& num_topk, const int& num_experts_per_rank) {
    const int units_per_expert = std::max(1, (num_max_tokens_per_rank * num_topk + num_experts_per_rank * 1024 - 1) /
                                             (num_experts_per_rank * 1024));
    const int units = num_experts_per_rank * units_per_expert;
    return std::clamp(static_cast<int>(kSm90FP8FP4AutoLagFraction * units + 0.5), kSm90FP8FP4AutoLagMinUnits, kSm90FP8FP4AutoLagMaxUnits);
}

// Schedule a symm buffer is sized for. Decided once here from the wave-size knob (Python `num_experts_per_wave`, 0 when unset) and
// the capacity, returned to Python with the ring capacity and the encoded lag and passed back at every launch, so the ring capacity
// and the kernel schedule can never disagree.
//   knob 0 (unset): kLag from kSm90FP8FP4AutoLagMinTokens tokens per rank (a lag-sized ring running the L2-lag schedule), kFullPool below it
//   knob -1:        kWave, ring sized by the occupancy heuristic at the capacity
//   knob N > 0:     kWave, ring sized for a fixed wave of N experts (at call time the wave size is re-derived from the stored capacity, like SM100)
enum class Sm90FP8FP4BufferSchedule { kFullPool, kWave, kLag };

static Sm90FP8FP4BufferSchedule get_buffer_schedule_sm90_fp8_fp4(const int& num_max_tokens_per_rank, const int& num_experts_per_wave_knob) {
    DG_HOST_ASSERT(num_experts_per_wave_knob >= -1);
    if (num_experts_per_wave_knob != 0)
        return Sm90FP8FP4BufferSchedule::kWave;
    return num_max_tokens_per_rank >= kSm90FP8FP4AutoLagMinTokens ? Sm90FP8FP4BufferSchedule::kLag : Sm90FP8FP4BufferSchedule::kFullPool;
}

// Template encoding consumed by the scheduler: lag + 1000 * group
static int get_l2_lag_encoded_sm90_fp8_fp4(const int& lag) {
    return lag > 0 ? lag + 1000 * kSm90FP8FP4AutoLagGroup : 0;
}

static int sm90_fp8_fp4_lag_units_of(const int& encoded) { return encoded % 1000; }
static int sm90_fp8_fp4_lag_group_of(const int& encoded) { return std::max(encoded / 1000, 1); }

// Ring capacity (in pool blocks) that the lag schedule needs: L2(p) is issued at most kSM90FP8FP4LagUnitM * (lag + group) pool
// blocks after L1(p), plus the blocks that may be in flight on top.
static int get_lag_ring_blocks_sm90_fp8_fp4(const int& lag, const int& group) {
    return static_cast<int>(layout::kSM90FP8FP4LagUnitM) * (lag + std::max(group, 1)) + kSm90FP8FP4LagRingMargin;
}

// Wave-layout helpers. The pool sizer below is the worst-case token span of a wave of `num_experts_per_wave`
// local experts; the chooser after it is the occupancy heuristic of the two-kernel path
// (`get_generic_num_experts_per_wave_for_mega_moe_sm90`) with the ring capacity as an upper bound, which is
// what the fused path adds: a wave whose span does not fit the ring would make the schedule wait on a slot
// the same wave still owns. The bound also narrows the tail-ratio sweep, so the two do not share code.
static int get_num_wave_pool_tokens_sm90_fp8_fp4(
    const int& num_ranks, const int& num_topk, const int& num_max_tokens_per_rank,
    const int& num_experts_per_wave, const int& block_m) {
    DG_HOST_ASSERT(num_max_tokens_per_rank % block_m == 0);
    const auto num_tokens_from_all_ranks = num_max_tokens_per_rank * num_ranks;
    if (num_experts_per_wave == 1)
        return num_tokens_from_all_ranks;

    return std::min(
        num_tokens_from_all_ranks * num_experts_per_wave,
        math::align(
            num_tokens_from_all_ranks * num_topk + num_experts_per_wave * (block_m - 1),
            block_m));
}

static int get_capped_num_experts_per_wave_sm90_fp8_fp4(
    const int& num_experts_per_rank, const int& num_tokens, const int& num_topk,
    const int& intermediate_hidden, const int& block_m, const int& block_n, const int& num_sms,
    const int& num_ring_tokens, const int& num_max_tokens_per_rank, const int& num_ranks) {
    int num_max_experts_per_wave = num_experts_per_rank;
    while (num_max_experts_per_wave > 0 and
           get_num_wave_pool_tokens_sm90_fp8_fp4(
               num_ranks, num_topk, num_max_tokens_per_rank,
               num_max_experts_per_wave, block_m) > num_ring_tokens)
        --num_max_experts_per_wave;
    DG_HOST_ASSERT(num_max_experts_per_wave > 0 and "Buffer size is too small");

    constexpr int kImbalanceFactor = 2;
    const float num_expected_tokens_per_expert =
        static_cast<float>(num_tokens * num_topk) / num_experts_per_rank;
    const int num_expected_m_blocks = std::max(
        ceil_div(static_cast<int>(std::ceil(num_expected_tokens_per_expert)), block_m), 1);
    const int num_l1_n_blocks = (2 * intermediate_hidden) / block_n;
    const int num_expected_l1_blocks_per_expert = num_expected_m_blocks * num_l1_n_blocks;
    int num_min_expected_experts_to_fill_sms =
        ceil_div(kImbalanceFactor * num_sms, num_expected_l1_blocks_per_expert);

    if (num_expected_tokens_per_expert < 1)
        num_min_expected_experts_to_fill_sms = num_experts_per_rank;
    if (num_min_expected_experts_to_fill_sms >= num_max_experts_per_wave)
        return num_max_experts_per_wave;
    if (num_expected_l1_blocks_per_expert >= num_sms)
        return num_min_expected_experts_to_fill_sms;

    const int num_sweep_max_experts_per_wave = std::min(
        num_max_experts_per_wave, num_min_expected_experts_to_fill_sms * 2);
    int best_num_experts_per_wave = num_min_expected_experts_to_fill_sms;
    float best_tail_ratio = -1.0f;
    for (int num_experts_per_wave = num_min_expected_experts_to_fill_sms;
         num_experts_per_wave <= num_sweep_max_experts_per_wave;
         ++num_experts_per_wave) {
        const int remainder = num_experts_per_rank % num_experts_per_wave;
        const float tail_ratio = remainder == 0 ?
            1.0f : static_cast<float>(remainder) / num_experts_per_wave;
        if (tail_ratio > best_tail_ratio) {
            best_tail_ratio = tail_ratio;
            best_num_experts_per_wave = num_experts_per_wave;
        }
    }
    return best_num_experts_per_wave;
}

// Decode single wave: the BLOCK_M-64 split-N topology under this many tokens per rank runs one wave of all local experts when its worst-case pool fits the ring.
static constexpr int kSm90FP8FP4SingleWaveMaxTokens = 256;

// Per-call wave schedule on lag-ring buffers: when the call's worst-case pool (num_ranks x per-rank token bound x topk rows plus one
// padding block per local expert) fits the ring, every pool block of the call maps to ring generation 0, so no slot is reused inside
// the call and the wave schedule cannot wait on a slot release. Without a caller bound the capacity is tested, which never fits.
static constexpr int kSm90FP8FP4CallWaveMaxTokens = 256;

static bool sm90_fp8_fp4_single_wave_pool_fits(const int& num_ranks, const int& num_topk, const int& num_wave_bound_tokens_per_rank,
                                       const int& num_experts_per_rank, const int& block_m, const int& num_ring_tokens) {
    return get_num_wave_pool_tokens_sm90_fp8_fp4(num_ranks, num_topk, num_wave_bound_tokens_per_rank, num_experts_per_rank, block_m) <= num_ring_tokens;
}

static bool sm90_fp8_fp4_is_decode_single_wave_call(const int& block_m, const int& num_tokens) {
    return block_m == 64 and num_tokens <= kSm90FP8FP4SingleWaveMaxTokens;
}

// Per-rank token count the M-keyed host rules are evaluated at: the caller's global bound when given (the same on every rank), else this rank's own count.
static int sm90_fp8_fp4_rule_tokens_per_rank(const int& num_tokens, const int& num_tokens_bound) {
    return num_tokens_bound > 0 ? num_tokens_bound : num_tokens;
}

static bool sm90_fp8_fp4_call_wave_class(const int& block_m, const int& num_tokens, const int& num_tokens_bound) {
    if (block_m == 64)
        return num_tokens <= kSm90FP8FP4SingleWaveMaxTokens;
    if (block_m == 128)
        return sm90_fp8_fp4_rule_tokens_per_rank(num_tokens, num_tokens_bound) <= kSm90FP8FP4CallWaveMaxTokens;
    return false;
}

// Publish-batch rule: calls with at least this many tokens per rank publish kSm90FP8FP4PullPublishBatch pull rows per release fence.
static constexpr int kSm90FP8FP4PullPublishMinTokens = 8192;
static constexpr int kSm90FP8FP4PullPublishBatch = 16;

static constexpr int kSm90FP8FP4PullEagerMaxTokens = 256;
static constexpr int kSm90FP8FP4PdlMaxTokens = 256;
// MXFP4 split-K: K range of half 1 in sixteenths (notes §52)
static constexpr int kSm90FP8FP4SplitKHalf1Sixteenths = 7;

static int get_num_max_pool_tokens_sm90_fp8_fp4(
    const int& num_ranks, const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_experts_per_rank) {
    return layout::get_sm90_fp8_fp4_max_pool_tokens(num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
}

static int get_num_padded_sf_pool_tokens_sm90_fp8_fp4(const int& num_data_pool_tokens) {
    int num_padded = 0;
    for (const int& block_m: layout::kSM90FP8FP4CandidateBlockM)
        num_padded = std::max(num_padded, layout::get_num_sf_ring_tokens(num_data_pool_tokens, block_m));
    return num_padded;
}

static bool is_candidate_block_m_sm90_fp8_fp4(const int& block_m) {
    return std::any_of(layout::kSM90FP8FP4CandidateBlockM, layout::kSM90FP8FP4CandidateBlockM + layout::kNumSM90FP8FP4CandidateBlockMs,
                       [=](const auto& candidate) { return candidate == block_m; });
}

static std::tuple<int, int> get_block_config_sm90_fp8_fp4(
    const int& num_ranks, const int& num_experts,
    const int& num_topk, const int& num_tokens) {
    const float expected_tokens_per_expert =
        static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const bool auto_split_mn = expected_tokens_per_expert >= 64.0f;
    if (auto_split_mn)   // 2 math warpgroups on the 128x256 tile (64x256 each, spill-free)
        return {128, 256};

    const int block_m = 64;
    const int num_epilogue_warpgroups = 2;

    DG_HOST_ASSERT(is_candidate_block_m_sm90_fp8_fp4(block_m));
    return {block_m, num_epilogue_warpgroups * 128};
}

static int get_num_experts_per_wave_sm90_fp8_fp4(
    const int& num_experts_per_rank, const int& num_tokens, const int& num_topk,
    const int& intermediate_hidden, const int& block_m, const int& block_n, const int& num_sms,
    const int& num_ring_tokens, const int& num_max_tokens_per_rank, const int& num_ranks,
    // Per-rank token count the ring-capacity clamp is evaluated at (<= num_max_tokens_per_rank)
    const int& num_wave_bound_tokens_per_rank,
    const int& num_tokens_bound = 0) {
    // Ring mode must derive the wave size from the ring capacity first and
    // foremost: a wave whose pool exceeds the ring would reuse slots inside a
    // single wave (L1 epilogue of generation g+1 waits on L2 consumption that
    // only happens after the wave's whole L1 phase) and deadlock. The
    // occupancy-driven early returns below are only safe when the ring covers
    // this call's whole pool.
    const int num_max_pool_tokens = get_num_max_pool_tokens_sm90_fp8_fp4(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const bool call_pool_fits_ring = num_ring_tokens < num_max_pool_tokens and
        sm90_fp8_fp4_call_wave_class(block_m, num_tokens, num_tokens_bound) and
        sm90_fp8_fp4_single_wave_pool_fits(num_ranks, num_topk, num_wave_bound_tokens_per_rank, num_experts_per_rank, block_m, num_ring_tokens);
    if (num_ring_tokens < num_max_pool_tokens and not call_pool_fits_ring)
        return get_capped_num_experts_per_wave_sm90_fp8_fp4(
            num_experts_per_rank, num_tokens, num_topk,
            intermediate_hidden, block_m, block_n, num_sms,
            num_ring_tokens, num_wave_bound_tokens_per_rank, num_ranks);

    if (call_pool_fits_ring or sm90_fp8_fp4_is_decode_single_wave_call(block_m, num_tokens))
        return num_experts_per_rank;

    const float expected_tokens_per_expert =
        static_cast<float>(num_tokens) * num_topk / num_experts_per_rank;
    if (block_m == 64 and expected_tokens_per_expert > 4.0f) {
        const int num_n_blocks_per_expert = (2 * intermediate_hidden) / block_n;
        const int wave = std::max(1, num_sms / std::max(1, num_n_blocks_per_expert));
        return std::min(wave, num_experts_per_rank);
    }
    if (expected_tokens_per_expert < 1.0f or expected_tokens_per_expert > 4.0f)
        return num_experts_per_rank;

    if (block_m == 64 and intermediate_hidden >= 3072) {
        const int num_n_blocks_per_expert = (2 * intermediate_hidden) / block_n;
        const int single_wave_blocks =
            num_experts_per_rank * num_n_blocks_per_expert;
        if (single_wave_blocks >= 4 * num_sms)
            return num_experts_per_rank;
    }
    return get_capped_num_experts_per_wave_sm90_fp8_fp4(
        num_experts_per_rank, num_tokens, num_topk,
        intermediate_hidden, block_m, block_n, num_sms,
        num_ring_tokens, num_max_tokens_per_rank, num_ranks);
}

// MXFP4 split-M (kernel kMXFP4SplitM, the 128 x 256 tile of the FP8 prefill path, cluster 1): tiled weights and the per-128 L2
// activation SF only. Chosen above kSm90FP8FP4SingleWaveMaxTokens tokens per rank, i.e. exactly where the split-N tile leaves its
// single wave of all local experts: split-N then runs waves of num_sms / n-blocks experts whose L2 tiles wait on the same wave's
// L1 output (Flash M320 / M384 L2 prologue p50 19 / 12 us vs 0.4 us split-M; split-N M256 -> M264 437 -> 531 us), while split-M
// keeps one schedule. With the split-M swap tails (kernel kMode 2 / 3) A/B vs split-N (notes pr440-mxfp4-port.md §32), Flash / Pro,
// 8..64 experts per rank: M <= 256 +0.5..+37 %, M >= 264 -0.6..-16 % up to M8192 (Pro M1024 within noise: +0.5 / -0.6..-1.5 %
// over seeds). The former rule (>= 18 L1 tiles per SM, before the swap tails) lost up to 14 % below its threshold.
static bool use_mxfp4_split_m_sm90_fp8_fp4(const int& num_tokens, const int& l2_act_sf_gran_k, const bool& fp4_tiled) {
    return fp4_tiled and l2_act_sf_gran_k == 128 and
        num_tokens > kSm90FP8FP4SingleWaveMaxTokens;
}

static std::tuple<int, int, int> get_block_mn_config_sm90_fp8_fp4(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden, const int& l2_act_sf_gran_k,
    const bool& fp4_weights = false, const bool& fp4_tiled = false,
    const bool& mxfp4_preexpanded = false,
    const bool& nvfp4_weights = false, bool nvfp4_split_n = false) {
    // NVFP4 defaults to split-M. MXFP4 uses its existing token-count heuristic.
    if (fp4_weights) {
        DG_HOST_ASSERT((2 * intermediate_hidden) % 512 == 0 and hidden % 512 == 0 and
                       "SM90 FP4 MegaMoE needs hidden and 2 x intermediate_hidden to be multiples of 512 (256-wide tile)");
        if (nvfp4_split_n)
            return {64, 256, 256};
        if (nvfp4_weights or mxfp4_preexpanded or use_mxfp4_split_m_sm90_fp8_fp4(num_tokens, l2_act_sf_gran_k, fp4_tiled))
            return {128, 256, 256};
        return {64, 256, 256};
    }
    const auto [block_m, num_epilogue_threads] = get_block_config_sm90_fp8_fp4(
        num_ranks, num_experts, num_topk, num_tokens);
    const float expected_tokens_per_expert =
        static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const bool split_m2 =
        block_m == 128 and num_epilogue_threads == 256;
    const bool decode_split_n_path =
        block_m == 64 and num_epilogue_threads == 256;
    // The split-N decode tile's post-SwiGLU output (BLOCK_N / 2 columns) must be exactly one L2 activation-SF group (kernel
    // static_assert): with the per-128 SF only the 256-wide tile qualifies; the 128-wide tile is reserved for the per-64 recipe.
    // The 2-CTA cluster pairs adjacent N blocks, so both N block counts must be even at the chosen
    // BLOCK_N (scheduler/mega_moe/inference.cuh kNumL1BlockNs/kNumL2BlockNs): 256-wide needs multiples of 512.
    const bool decode_tile_n_256_fits = (2 * intermediate_hidden) % 512 == 0 and hidden % 512 == 0;
    const bool decode_use_block_n_256 = decode_split_n_path and decode_tile_n_256_fits and
        (l2_act_sf_gran_k == 128 or (intermediate_hidden >= 2048 and expected_tokens_per_expert >= 0.25f));
    DG_HOST_ASSERT((not decode_split_n_path or decode_use_block_n_256 or l2_act_sf_gran_k == 64) &&
                   "the 128-wide decode tile needs the per-64 L2 activation scale: with the per-128 scale hidden and "
                   "2 x intermediate_hidden must be multiples of 512 (256-wide tile, even N block counts)");
    const int block_n = (split_m2 or decode_use_block_n_256) ? 256 : 128;
    return {block_m, block_n, num_epilogue_threads};
}

// Lag schedule: the ring holds the lag + group units plus the in-flight blocks (get_lag_ring_blocks_sm90_fp8_fp4), sized at BLOCK_M 128.
static std::pair<int, int> get_lag_ring_tokens_sm90_fp8_fp4(
    const int& num_ranks, const int& num_max_tokens_per_rank, const int& num_topk, const int& num_experts_per_rank) {
    const int lag = get_auto_late_lag_sm90_fp8_fp4(num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const int lag_encoded = get_l2_lag_encoded_sm90_fp8_fp4(lag);
    const int num_max_pool_tokens = get_num_max_pool_tokens_sm90_fp8_fp4(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const int tokens = get_lag_ring_blocks_sm90_fp8_fp4(lag, sm90_fp8_fp4_lag_group_of(lag_encoded)) * 128;
    // Clamping to the full pool leaves the encoded lag describing more ring than is allocated, which is
    // safe: a pool-sized ring never wraps, so the lag schedule has no capacity constraint to violate (and the
    // launch skips the wrap assertion for it).
    return {std::min(math::align(tokens, layout::kSM90FP8FP4LCMBlockM), num_max_pool_tokens), lag_encoded};
}

// Wave schedule: the ring capacity is derived from the wave size, mirroring SM100's causality
// (E_wave is decided first, the pool capacity is derived from it) instead of
// deriving E_wave from a user-supplied capacity. -1 = auto wave size from the occupancy heuristic,
// N > 0 = fixed wave size for the derivation only.
static int get_wave_ring_tokens_sm90_fp8_fp4(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_experts_per_wave_knob, const int& l2_act_sf_gran_k) {
    // Size with the worst-case token count: block_m is monotone in num_tokens,
    // so the sizing block_m >= any call-time block_m and the call-time capacity
    // clamp never fires for buffers derived here.
    const auto [block_m, block_n, num_epilogue_threads] = get_block_mn_config_sm90_fp8_fp4(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden, l2_act_sf_gran_k);
    const int num_max_pool_tokens = get_num_max_pool_tokens_sm90_fp8_fp4(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    int num_experts_per_wave;
    if (num_experts_per_wave_knob > 0) {
        num_experts_per_wave = std::min(num_experts_per_wave_knob, num_experts_per_rank);
    } else {
        // Auto: the capacity is what this call is about to derive, so the wave comes from the occupancy
        // heuristic with the full pool as the bound -- the cap is then a no-op, since a wave of every local
        // expert spans at most a full pool. The per-call chooser cannot be used here: its gates read the
        // stored ring capacity, which does not exist yet.
        num_experts_per_wave = get_capped_num_experts_per_wave_sm90_fp8_fp4(
            num_experts_per_rank, num_max_tokens_per_rank, num_topk,
            intermediate_hidden, block_m, block_n, runtime->get_num_sms(),
            num_max_pool_tokens, num_max_tokens_per_rank, num_ranks);
        // Floor at 2: a wave-1 ring holds exactly the recv working set, leaving no
        // headroom between producer and consumer.
        num_experts_per_wave = std::min(std::max(num_experts_per_wave, 2), num_experts_per_rank);
    }
    return std::min(math::align(get_num_wave_pool_tokens_sm90_fp8_fp4(
                        num_ranks, num_topk, num_max_tokens_per_rank, num_experts_per_wave, block_m),
                    layout::kSM90FP8FP4LCMBlockM),
                    num_max_pool_tokens);
}

// Ring capacity (0 = full-pool buffers, no ring) and encoded L2 lag (0 = wave schedule) of a symm buffer.
static std::pair<int, int> get_num_ring_tokens_for_sm90_fp8_fp4_mega_moe(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_experts_per_wave_knob, const int& l2_act_sf_gran_k) {
    const auto schedule = get_buffer_schedule_sm90_fp8_fp4(num_max_tokens_per_rank, num_experts_per_wave_knob);
    if (schedule == Sm90FP8FP4BufferSchedule::kFullPool)
        return {0, 0};
    DG_HOST_ASSERT(num_max_tokens_per_rank % layout::kSM90FP8FP4LCMBlockM == 0 and
                   "num_max_tokens_per_rank must be token-aligned before deriving a ring capacity");
    if (schedule == Sm90FP8FP4BufferSchedule::kLag)
        return get_lag_ring_tokens_sm90_fp8_fp4(num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    return {get_wave_ring_tokens_sm90_fp8_fp4(
                num_ranks, num_experts, num_experts_per_rank,
                num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                num_experts_per_wave_knob, l2_act_sf_gran_k),
            0};
}

// Weight-SF staging slot of one math warpgroup (floats; kernel `kNumWeightSFFloatsPerWG`); `wg_block_n` is the warpgroup's N extent.
static int get_weight_sf_floats_per_warpgroup_sm90_fp8_fp4(const int& hidden, const int& intermediate_hidden, const int& wg_block_n) {
    const int num_sf_groups_per_wg = wg_block_n >= 128 ? wg_block_n / 128 : 1;
    return std::max(2 * (hidden / 128), num_sf_groups_per_wg * (intermediate_hidden / 128));
}

// L2 stage mode 4 parks the four unwanted rows of every stmatrix.x4 in the warpgroup's weight-SF slot, which must hold at least this many bytes (kernel static_assert).
static constexpr int kSm90FP8FP4StmatrixJunkSlotBytes = 256;

static std::pair<int, int> get_pipeline_config_sm90_fp8_fp4(
    const int& smem_capacity,
    const int& num_experts, const int& hidden, const int& intermediate_hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const bool& half_l2_cd = false,
    const int& l2_cd_passes = 0,
    const int& tile_table_entries = 0,
    const int& l2_act_sf_gran_k = 64,
    const bool& early_combine = false,
    const int& pull_publish_batch = 1,
    const bool& fp4_weights = false,
    const int& mxfp4_expanded_buffers = 1,
    const bool& mxfp4_preexpanded = false,
    const bool& nvfp4_weights = false, bool kperm64 = false) {
    constexpr int kSmemAlignment = 1024;
    const int num_l2_cd_passes = l2_cd_passes != 0 ? l2_cd_passes : (half_l2_cd ? 2 : 1);

    const int smem_expert_count_bytes = num_experts * static_cast<int>(sizeof(uint32_t));
    const int smem_send_buffers_size = align(
        static_cast<int>(layout::Buffer(layout::Data(hidden), num_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment);
    const int smem_dispatch_size = smem_send_buffers_size;

    const int smem_cd_l1 = block_m * (block_n / 2);
    const int smem_cd_l2 = block_m * (block_n / num_l2_cd_passes) * static_cast<int>(sizeof(nv_bfloat16));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    const int smem_sfa_per_stage =
        align((l2_act_sf_gran_k == block_k ? 1 : 2) * block_m * static_cast<int>(sizeof(float)), 128);
    // Packed FP4 stages hold K/2 bytes and one scale byte per K32 (MXFP4) or K16 (NVFP4).
    // Expanded E4M3 tiles live outside the stage ring.
    const int smem_b_per_stage = fp4_weights and not mxfp4_preexpanded ? block_n * block_k / 2 : block_n * block_k;
    const int smem_sfb_per_stage = fp4_weights and not mxfp4_preexpanded
        ? layout::sm90_fp4_sfb_bytes(block_n, block_k, nvfp4_weights) : 0;
    const int smem_expanded_b = fp4_weights and not mxfp4_preexpanded ? mxfp4_expanded_buffers * block_n * block_k : 0;
    const int smem_per_stage = block_m * block_k + smem_b_per_stage +
                               smem_sfa_per_stage + smem_sfb_per_stage;

    const int num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int wg_block_n = (block_m == 64 and num_epilogue_warpgroups > 1) ? block_n / num_epilogue_warpgroups :
        ((block_m == 128 and block_n == 256 and num_epilogue_warpgroups == 4) ? 128 : block_n);
    const int weight_sf_floats_per_wg = get_weight_sf_floats_per_warpgroup_sm90_fp8_fp4(hidden, intermediate_hidden, wg_block_n);
    const int smem_weight_sf = align(
        num_epilogue_warpgroups * weight_sf_floats_per_wg * static_cast<int>(sizeof(float)), 128);

    const int smem_barriers_fixed = (num_dispatch_warps + 2 * num_epilogue_warps) * 8;
    const int smem_barriers_per_stage = 2 * 8;
    const int smem_early_combine = early_combine ? num_dispatch_warps * 8 + 64 + 8 : 0;
    const int smem_tile_table = tile_table_entries * 8;
    const int smem_tile_table_region = std::max(smem_tile_table, smem_expert_count_bytes) + 8;
    const int smem_pull_pending = pull_publish_batch > 1 ?
        align(num_dispatch_warps * pull_publish_batch * static_cast<int>(sizeof(uint32_t)), 16) + 8 : 0;
    const int smem_nvfp4_lut = nvfp4_weights ? 128 * 8 * (kperm64 ? 8 : 1) : 0;
    const int smem_fixed = smem_dispatch_size + smem_cd + smem_expanded_b + smem_weight_sf + smem_barriers_fixed + smem_early_combine +
                           smem_tile_table_region + smem_pull_pending + smem_nvfp4_lut;

    const int num_stages = (smem_capacity - smem_fixed) /
                           (smem_per_stage + smem_barriers_per_stage);
    if (num_stages < 2)
        return {0, 0};
    const int smem_size = smem_fixed + num_stages * (smem_per_stage + smem_barriers_per_stage);
    DG_HOST_ASSERT(smem_size <= smem_capacity);
    return {num_stages, smem_size};
}

// Mirror the kernel's pre-barrier region (send buffers, CD staging and the GEMM stages) so a hidden size the
// combine vectorization cannot serve is rejected before JIT compilation.
static uint32_t get_sm90_fp8_fp4_pre_barrier_smem_size_for_combine(
    const int& hidden, const MegaMoESM90FP8FP4Config& config) {
    constexpr int kSmemAlignment = 1024;
    const int num_dispatch_warps = config.num_dispatch_threads / 32;
    const int num_l2_cd_passes = config.l2_cd_passes != 0 ? config.l2_cd_passes : (config.half_l2_cd ? 2 : 1);
    const int smem_send_buffers = align(
        static_cast<int>(layout::Buffer(layout::Data(hidden), num_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment);
    const int smem_cd_l1 = config.block_m * (config.block_n / 2);
    const int smem_cd_l2 = config.block_m * (config.block_n / num_l2_cd_passes) *
                           static_cast<int>(sizeof(nv_bfloat16));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);
    const int smem_b_per_stage = config.fp4_weights and not config.mxfp4_preexpanded ? config.block_n * config.block_k / 2 : config.block_n * config.block_k;
    const int smem_expanded_b = config.fp4_weights and not config.mxfp4_preexpanded ? config.mxfp4_expanded_buffers * config.block_n * config.block_k : 0;
    const int smem_gemm = config.num_stages *
        (config.block_m * config.block_k + smem_b_per_stage);
    return static_cast<uint32_t>(smem_send_buffers + smem_cd + smem_expanded_b + smem_gemm);
}

// Split-N uses a sliced combine and reuses retired scale stages for its work list.
// Only MXFP4 surfaces these diagnostics. NVFP4 uses the same checks to fall back to split-M.
static std::optional<std::string> sm90_fp4_split_n_error(
    const MegaMoESM90FP8FP4Config& config, int hidden, int intermediate_hidden,
    int num_topk, int capacity, int num_sms, int l2_act_sf_gran_k) {
    if (config.mxfp4_decode_mode >= 4 and
        std::min(hidden, intermediate_hidden) / config.block_k < config.num_stages)
        return std::format("SM90 MXFP4 register-A requires H/block_k and I/block_k >= pipeline stages; "
                           "got H={}, I={}, block_k={}, stages={}",
                           hidden, intermediate_hidden, config.block_k, config.num_stages);

    const int warps = config.num_epilogue_threads / 32;
    const auto smem = get_sm90_fp8_fp4_pre_barrier_smem_size_for_combine(hidden, config);
    if (not layout::is_sm90_fp8_fp4_moe_combine_vectorization_legal(hidden, warps, smem, false))
        return "SM90 FP8/FP4 MegaMoE hidden size is incompatible with the selected combine vectorization";
    const auto chunks = layout::get_sm90_fp8_fp4_moe_combine_num_chunks(hidden, warps, smem, false);
    const auto row_bytes = hidden * layout::kSM90FP8FP4CombineElemBytes;
    const auto chunk_bytes = row_bytes / chunks;
    const auto slice = layout::get_sm90_mxfp4_combine_slice_bytes(hidden, num_topk, warps, chunk_bytes);
    if (row_bytes % slice != 0 or num_topk * slice > chunk_bytes)
        return std::format("SM90 MXFP4 decode combine requires each chunk to hold topk slices; "
                           "got chunk_bytes={}, topk={}, slice_bytes={}", chunk_bytes, num_topk, slice);

    const int groups = config.block_k / l2_act_sf_gran_k;
    const auto sfa = align(groups * config.block_m * static_cast<int>(sizeof(float)), 128);
    const auto sfb = layout::sm90_fp4_sfb_bytes(config.block_n, config.block_k, config.nvfp4_weights);
    const auto required = layout::get_sm90_fp8_fp4_moe_combine_worklist_bytes(capacity, num_sms, warps);
    const auto available = config.num_stages * (sfa + sfb);
    if (required > available)
        return std::format("SM90 MXFP4 decode combine requires the work list to fit retired SFA/SFB stages; "
                           "got required_bytes={}, available_bytes={}", required, available);
    return std::nullopt;
}

// A bounded NVFP4 split-N candidate can exceed the resources of a legal split-M launch.
// Reject only tile-dependent limits here. Invalid inputs still fail on both paths.
static std::optional<MegaMoESM90FP8FP4Config> try_mega_moe_config_sm90_fp8_fp4(
    int num_ranks, int num_experts, int num_experts_per_rank,
    int num_max_tokens_per_rank, int num_tokens, int num_topk,
    int hidden, int intermediate_hidden, int num_padded_sf_pool_tokens,
    int l2_act_sf_gran_k, int num_ring_tokens, int num_tokens_bound, int l2_lag_encoded_in,
    bool fp4_weights, bool fp4_tiled, bool split_k_hint, bool mxfp4_preexpanded,
    bool nvfp4_weights, bool kperm64, bool nvfp4_split_n) {
    DG_HOST_ASSERT(not nvfp4_weights or (fp4_weights and fp4_tiled and not mxfp4_preexpanded and
                                         not split_k_hint and l2_act_sf_gran_k == 128 and intermediate_hidden >= 512));
    const auto [block_m, block_n, num_epilogue_threads] = get_block_mn_config_sm90_fp8_fp4(
        num_ranks, num_experts, num_experts_per_rank,
        num_tokens, num_topk, hidden, intermediate_hidden, l2_act_sf_gran_k,
        fp4_weights, fp4_tiled, mxfp4_preexpanded, nvfp4_weights, nvfp4_split_n);
    const bool fp4_split_m = fp4_weights and block_m == 128;
    const int l2_lag_encoded = l2_lag_encoded_in >= 0 ? l2_lag_encoded_in : 0;
    const int mxfp4_expanded_buffers = fp4_weights ? 2 : 1;
    const bool mxfp4_swap_ab = fp4_weights and not fp4_split_m;
    const float mxfp4_expected_tokens_per_expert =
        static_cast<float>(sm90_fp8_fp4_rule_tokens_per_rank(num_tokens, num_tokens_bound)) * num_ranks * num_topk / num_experts;
    // Larger register-A buckets pay off only above these routing-density thresholds.
    const int fp4_rs_decode_mode = nvfp4_split_n ? 4 : mxfp4_expected_tokens_per_expert > 26.0f ? 7 :
        (mxfp4_expected_tokens_per_expert > 20.0f ? 6 :
         (mxfp4_expected_tokens_per_expert > 12.0f ? 5 : 4));
    const int mxfp4_decode_mode = not fp4_weights ? 0 :
        (fp4_tiled ? (mxfp4_swap_ab ? fp4_rs_decode_mode : 3) :
         (mxfp4_swap_ab ? 2 : 1));
    const int block_k = 128;
    // split-M reuses epilogue shared memory across tiles through a three-K-block handoff.
    if (fp4_split_m and (hidden / block_k < 3 or intermediate_hidden / block_k < 3))
        DG_HOST_UNREACHABLE(std::format(
            "SM90 MXFP4 split-M requires H/block_k and I/block_k >= 3; got H={}, I={}, block_k={}",
            hidden, intermediate_hidden, block_k));
    const int num_sms = runtime->get_num_sms();
    const bool cluster_pairing_valid =
        num_sms % 2 == 0 and
        ((2 * intermediate_hidden) / block_n) % 2 == 0 and
        (hidden / block_n) % 2 == 0 and
        (2 * intermediate_hidden) % block_n == 0 and hidden % block_n == 0;
    const int cluster_size = (block_m == 128 and block_n == 256 and cluster_pairing_valid and not fp4_weights) ? 2 : 1;
    const bool multicast_on_b = cluster_size == 2;
    const int num_max_pool_tokens = get_num_max_pool_tokens_sm90_fp8_fp4(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    // Scheduler tags encode the full-capacity pool, even when this call uses a smaller ring or bound.
    const auto tile_tag_bits = layout::get_sm90_fp8_fp4_tile_tag_bits(
        num_experts_per_rank, num_max_pool_tokens / block_m, (2 * intermediate_hidden) / block_n, hidden / block_n);
    if (tile_tag_bits > layout::kSM90FP8FP4TileTagBits) {
        if (nvfp4_split_n)
            return std::nullopt;
        DG_HOST_UNREACHABLE(std::format(
            "SM90 FP8/FP4 MegaMoE requires at most {} tile-tag bits; got {}",
            layout::kSM90FP8FP4TileTagBits, tile_tag_bits));
    }
    // 0 means "no ring": data pools sized by the full pool (legacy behavior).
    const int num_effective_ring_tokens = num_ring_tokens == 0 ? num_max_pool_tokens : num_ring_tokens;
    DG_HOST_ASSERT(num_tokens_bound == 0 or num_tokens_bound >= num_tokens);
    // the M-keyed rules below read the bound as given, so a bound above the capacity would pick a schedule for traffic this buffer cannot receive
    DG_HOST_ASSERT(num_tokens_bound <= num_max_tokens_per_rank);
    const int call_bound = num_tokens_bound > 0 ? num_tokens_bound : num_max_tokens_per_rank;
    const int num_wave_bound_tokens_per_rank =
        std::min(num_max_tokens_per_rank, align(std::max(call_bound, 1), layout::kSM90FP8FP4LCMBlockM));
    // a qualifying call on a lag ring whose worst-case single-wave pool fits runs the wave schedule (kL2LagUnits 0) on the same ring
    const int l2_lag_units_buffer = sm90_fp8_fp4_lag_units_of(l2_lag_encoded);
    const bool call_wave_schedule = l2_lag_units_buffer > 0 and num_ring_tokens != 0 and
        sm90_fp8_fp4_call_wave_class(block_m, num_tokens, num_tokens_bound) and
        sm90_fp8_fp4_single_wave_pool_fits(num_ranks, num_topk, num_wave_bound_tokens_per_rank, num_experts_per_rank, block_m, num_ring_tokens);
    // every other call on a lag ring runs the lag of its own per-rank token bound, never above the buffer's (the ring demand grows with the lag)
    const int l2_lag_units_call = std::min(l2_lag_units_buffer,
        get_auto_late_lag_sm90_fp8_fp4(num_wave_bound_tokens_per_rank, num_topk, num_experts_per_rank));
    DG_HOST_ASSERT(get_lag_ring_blocks_sm90_fp8_fp4(l2_lag_units_call, sm90_fp8_fp4_lag_group_of(l2_lag_encoded)) <=
                   get_lag_ring_blocks_sm90_fp8_fp4(l2_lag_units_buffer, sm90_fp8_fp4_lag_group_of(l2_lag_encoded)) &&
                   "the buffer's ring must hold the call's lag schedule");
    const int l2_lag_encoded_launch = call_wave_schedule ? 0 : get_l2_lag_encoded_sm90_fp8_fp4(l2_lag_units_call);
    const int l2_lag_units = sm90_fp8_fp4_lag_units_of(l2_lag_encoded_launch);
    DG_HOST_ASSERT((l2_lag_units == 0 or num_ring_tokens != 0) && "the L2-lag schedule needs a ring-sized buffer");
    if (num_ring_tokens != 0) {
        DG_HOST_ASSERT(num_ring_tokens % layout::kSM90FP8FP4LCMBlockM == 0);
        DG_HOST_ASSERT(num_ring_tokens <= num_max_pool_tokens);
        if (l2_lag_units > 0) {
            DG_HOST_ASSERT(num_ring_tokens % block_m == 0);
            // the wrap constraint is the allocation's own block count (get_lag_ring_blocks_sm90_fp8_fp4, sized at BLOCK_M 128 for the buffer's
            // lag; the call's lag and BLOCK_M are at most those). A ring clamped to the full pool never reuses a slot, so it is exempt
            if (num_ring_tokens < num_max_pool_tokens) {
                const int group = sm90_fp8_fp4_lag_group_of(l2_lag_encoded_launch);
                DG_HOST_ASSERT(num_ring_tokens / block_m >= get_lag_ring_blocks_sm90_fp8_fp4(l2_lag_units, group) &&
                               "Lag schedule: the ring must hold the lag + group units plus the in-flight blocks");
            }
        } else {
            const int num_min_ring_tokens = get_num_wave_pool_tokens_sm90_fp8_fp4(
                num_ranks, num_topk, call_wave_schedule ? num_wave_bound_tokens_per_rank : num_max_tokens_per_rank, 1, block_m);
            DG_HOST_ASSERT(num_ring_tokens >= num_min_ring_tokens &&
                           "Ring capacity must be within [tokens from all ranks, full pool]");
        }
    }
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;

    // The wave size is re-derived from the (derived-at-allocation) capacity via
    // the occupancy heuristic, with the capacity clamp evaluated at this call's per-rank token bound (num_tokens_bound).
    const int num_experts_per_wave = l2_lag_units > 0 ? num_experts_per_rank :
        get_num_experts_per_wave_sm90_fp8_fp4(
            num_experts_per_rank, num_tokens, num_topk,
            intermediate_hidden, block_m, block_n, num_sms,
            num_effective_ring_tokens, num_max_tokens_per_rank, num_ranks,
            num_wave_bound_tokens_per_rank, num_tokens_bound);
    DG_HOST_ASSERT((not call_wave_schedule or block_m != 128 or num_experts_per_wave == num_experts_per_rank) &&
                   "the BLOCK_M-128 per-call wave schedule expects one wave of all local experts");

    const bool reduce_decode_threads = num_epilogue_threads == 128;
    const bool decode_split_n =
        block_m == 64 and num_epilogue_threads == 256;
    const bool split_m2 =
        block_m == 128 and num_epilogue_threads == 256;
    const bool shrink_non_epilogue = reduce_decode_threads or decode_split_n or split_m2;
    const int num_dispatch_threads =
        (num_epilogue_threads == 512 or shrink_non_epilogue) ? 64 : 128;
    const bool split_sfa_loader_warp = false;
    const int num_non_epilogue_threads =
        split_sfa_loader_warp ? 128 :
            ((num_epilogue_threads == 512 or shrink_non_epilogue) ? 64 : 128);
    DG_HOST_ASSERT((num_dispatch_threads + num_non_epilogue_threads) % 128 == 0);

    // Early combine (kernel kEarlyCombineMode 1) is selected from hidden >= 512 x topk (the staging bound of the original dispatch-warp
    // receiver, kept as the selection threshold)
    const int num_combine_warps = num_epilogue_threads / 32;
    const int num_ec_token_stripes = ceil_div(num_max_tokens_per_rank, num_sms * num_combine_warps);
    const int num_ec_claim_words = ceil_div(num_ec_token_stripes * num_combine_warps, 32);
    const bool early_combine_fits_smem = hidden >= 512 * num_topk and
        num_ec_token_stripes <= 32 and 32 + num_ec_claim_words * 4 <= 64;
    const int num_task_pool_tokens = num_max_pool_tokens;
    DG_HOST_ASSERT(num_task_pool_tokens <= num_max_pool_tokens and num_task_pool_tokens % block_m == 0);
    const int tile_table_entries = layout::get_sm90_fp8_fp4_tile_table_entries_compact<int>(
        num_task_pool_tokens, block_m, (2 * intermediate_hidden) / block_n, hidden / block_n, num_sms);
    const bool ring_mode_pull = num_ring_tokens != 0 and num_effective_ring_tokens < num_max_pool_tokens;
    const auto pull_publish_batch_fits_ring = [&](const int& n) {
        return not ring_mode_pull or
               n * num_sms * (num_dispatch_threads / 32) < (num_effective_ring_tokens / block_m - num_experts_per_rank - 1) * block_m;
    };
    const bool pull_publish_rule_on = sm90_fp8_fp4_rule_tokens_per_rank(num_tokens, num_tokens_bound) >= kSm90FP8FP4PullPublishMinTokens and
        pull_publish_batch_fits_ring(kSm90FP8FP4PullPublishBatch);
    const int pull_publish_batch = pull_publish_rule_on ? kSm90FP8FP4PullPublishBatch : 1;
    // Publish-batch bound (ring mode): a dispatch warp at pool block p waits for the L1 consumers of block p - R (R = ring blocks),
    // which need every row of that block published. The kernel publishes a warp's pending rows before it blocks on a slot; this
    // bound additionally keeps the batch's unpublished span (N x 264 / block_m + one partial tail block per expert) inside the ring.
    if (pull_publish_batch > 1 and ring_mode_pull) {
        DG_HOST_ASSERT(pull_publish_batch_fits_ring(pull_publish_batch) &&
                       "publish batch too large for the ring: a warp's pending rows could be needed by the ring slot it waits for");
    }
    const bool split_phase_prefill =
        block_m == 128 and block_n == 256 and hidden >= 4096;
    bool half_l2_cd = split_m2;
    int l2_cd_passes = 0;
    int l2_stage_mode = 0;
    if (split_m2) {
        // row passes on the quarter-width buffer: stmatrix (mode 4) when the weight-SF slot holds kSm90FP8FP4StmatrixJunkSlotBytes, else plain stores (mode 2)
        const int weight_sf_slot_bytes =
            get_weight_sf_floats_per_warpgroup_sm90_fp8_fp4(hidden, intermediate_hidden, block_n) * static_cast<int>(sizeof(float));
        l2_stage_mode = weight_sf_slot_bytes >= kSm90FP8FP4StmatrixJunkSlotBytes ? 4 : 2;
        l2_cd_passes = l2_stage_mode != 0 ? 4 : 2;
    }
    auto [num_stages, smem_size] = get_pipeline_config_sm90_fp8_fp4(
        SM90ArchSpec::smem_capacity,
        num_experts, hidden, intermediate_hidden,
        block_m, block_n, block_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        half_l2_cd, l2_cd_passes, tile_table_entries, l2_act_sf_gran_k,
        early_combine_fits_smem, pull_publish_batch, fp4_weights,
        mxfp4_expanded_buffers, mxfp4_preexpanded, nvfp4_weights, kperm64);
    if (nvfp4_split_n and num_stages < 2)
        return std::nullopt;
    DG_HOST_ASSERT(num_stages >= 2);
    if (not split_m2 and split_phase_prefill and num_stages < 3 and not fp4_weights) {
        const auto [ns_half, sz_half] = get_pipeline_config_sm90_fp8_fp4(
            SM90ArchSpec::smem_capacity,
            num_experts, hidden, intermediate_hidden,
            block_m, block_n, block_k,
            num_dispatch_threads / 32, num_epilogue_threads / 32,
            /*half_l2_cd=*/true,
            0, tile_table_entries, l2_act_sf_gran_k, early_combine_fits_smem != 0, pull_publish_batch);
        if (ns_half > num_stages) {
            half_l2_cd = true;
            num_stages = ns_half;
            smem_size = sz_half;
        }
    }

    // The early-combine signal reads the k-block kNumStages ahead of the current tile, so both GEMMs need
    // strictly more k-blocks than stages (impls/sm90_fp8_fp4_mega_moe.cuh, kEarlyCombine). num_stages is only
    // final here; the smem above was sized with early combine on, so demoting now over-allocates, never under.
    const int early_combine = (early_combine_fits_smem != 0 and
                               hidden / block_k > num_stages and
                               intermediate_hidden / block_k > num_stages) ? 1 : 0;
    const auto split_k_half_fits = [&](const int& num_k_blocks) {
        const int half1 = 2 * (num_k_blocks * kSm90FP8FP4SplitKHalf1Sixteenths / 32);
        const int min_half = std::min(half1, num_k_blocks - half1);
        return min_half > 0 and (not early_combine or min_half > num_stages);
    };

    // MXFP4 small-B split-K (notes §52): compiled only on the caller's hint (`split_k`: a decode step of one global token, where a rank
    // typically holds <= 2 experts) on the register-A swap kernel with a wave schedule. The kernel decides per launch from the recv counts
    // (every local expert <= 32 tokens, the tile halves fit the grid), so the instance is correct for any routing; but the split code
    // alone re-allocates the shared N8 loop (496 -> 510 SASS instructions: B 2..8 +1.3..+2.5 %), so calls without the hint keep the
    // instance without it. The caller selects the hint through the split_k API argument.
    const int split_k_max_tokens = (split_k_hint and fp4_tiled and mxfp4_swap_ab and
                                    mxfp4_decode_mode >= 4 and l2_lag_units == 0 and cluster_size == 1 and num_epilogue_threads == 256 and
                                    num_experts_per_wave == num_experts_per_rank and
                                    tile_tag_bits < layout::kSM90FP8FP4TileTagBits and
                                    (hidden / block_k) % 2 == 0 and (intermediate_hidden / block_k) % 2 == 0 and
                                    split_k_half_fits(hidden / block_k) and split_k_half_fits(intermediate_hidden / block_k) and
                                    layout::get_sm90_fp8_fp4_split_k_max_pool_blocks(
                                        num_experts_per_rank, num_sms, 2 * intermediate_hidden, hidden, block_n) > 0 and
                                    // both halves of two experts' L1 tiles fit the grid: one-expert-only splitting (Pro: 2 x 24 L1 n-blocks per
                                    // m-block, 78 SMs) almost never triggers and the instance still pays the code (Pro B=1 +1.3 us, notes §52)
                                    4 * ((2 * intermediate_hidden) / block_n) <= num_sms) ? 32 : 0;
    // half 1 (the CTA that hands its partial over) gets the shorter K range, 2 x floor(K x h / 32) k-blocks (even); Flash EP8 B=1, h = 8 / 7
    // / 6: 50.1 / 47.2 / 48.9 us (notes §52). Every half needs more than num_stages
    // k-blocks with early combine (kernel static_assert)
    const int split_k_half1_sixteenths = split_k_max_tokens > 0 ? kSm90FP8FP4SplitKHalf1Sixteenths : 8;
    DG_HOST_ASSERT(split_k_half1_sixteenths >= 1 and split_k_half1_sixteenths <= 15);

    const MegaMoESM90FP8FP4Config config {
        block_m, block_n, block_k,
        cluster_size,
        num_max_pool_tokens, num_task_pool_tokens, num_padded_sf_pool_tokens,
        num_effective_ring_tokens,
        swizzle_acts_mode, swizzle_weights_mode,
        num_experts_per_wave,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        half_l2_cd,
        multicast_on_b,
        l2_lag_encoded_launch,
        l2_cd_passes,
        l2_stage_mode,
        early_combine,
        pull_publish_batch,
        fp4_weights,
        mxfp4_expanded_buffers,
        mxfp4_decode_mode,
        mxfp4_swap_ab,
        split_k_max_tokens,
        split_k_half1_sixteenths,
        mxfp4_preexpanded,
        nvfp4_weights
    };
    if (mxfp4_swap_ab) {
        if (const auto error = sm90_fp4_split_n_error(config, hidden, intermediate_hidden, num_topk,
                                                     num_max_tokens_per_rank, num_sms, l2_act_sf_gran_k)) {
            if (nvfp4_split_n)
                return std::nullopt;
            DG_HOST_UNREACHABLE(*error);
        }
    }
    return config;
}

static MegaMoESM90FP8FP4Config get_mega_moe_config_sm90_fp8_fp4(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_padded_sf_pool_tokens,
    const int& l2_act_sf_gran_k,
    const int& num_ring_tokens = 0,
    // > 0: the caller's bound on this call's token count on EVERY rank (the same value on every rank); 0: use the capacity
    const int& num_tokens_bound = 0,
    // encoded L2-lag schedule the symm buffer was sized for (the value the sizing returned); -1 = none, i.e. the wave schedule
    const int& l2_lag_encoded_in = -1,
    const bool& fp4_weights = false,
    // Tiled FP4 weights use decode modes 3..7. NVFP4 uses modes 3 and 4.
    const bool& fp4_tiled = false,
    // caller hint for the MXFP4 small-B split-K instance (see split_k_max_tokens below)
    const bool& split_k_hint = false,
    const bool& mxfp4_preexpanded = false,
    bool nvfp4_weights = false, bool kperm64 = false, bool enable_nvfp4_split_n = false) {
    const auto make_config = [&](bool split_n) {
        return try_mega_moe_config_sm90_fp8_fp4(
            num_ranks, num_experts, num_experts_per_rank, num_max_tokens_per_rank,
            num_tokens, num_topk, hidden, intermediate_hidden, num_padded_sf_pool_tokens,
            l2_act_sf_gran_k, num_ring_tokens, num_tokens_bound, l2_lag_encoded_in,
            fp4_weights, fp4_tiled, split_k_hint, mxfp4_preexpanded, nvfp4_weights, kperm64, split_n);
    };
    // All ranks, including idle ranks, must select the same tile from the common bound.
    if (nvfp4_weights and enable_nvfp4_split_n and num_tokens_bound > 0 and num_tokens_bound <= 64) {
        if (const auto config = make_config(true))
            return *config;
    }
    return make_config(false).value();
}

} // namespace deep_gemm
