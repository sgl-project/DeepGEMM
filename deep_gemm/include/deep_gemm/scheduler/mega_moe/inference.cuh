#pragma once

#include <cutlass/arch/barrier.h>
#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

// TODO: add MegaMoE namespace
namespace deep_gemm::sched {

// Get minimal L1 warmup waves to ensure no L1 -> L2 deadlock
// constexpr func, no runtime overhead in kernel
CUTLASS_HOST_DEVICE constexpr
int get_num_l1_warmup_waves(
    const int& num_total_m_blocks,
    const int& num_clusters,
    const int& num_l1_n_clusters,
    const int& num_l2_n_clusters,
    const int& max_group_m = 4) {
    // The first L2 wave may touch multiple M blocks (plus up to `max_group_m - 1` swizzled peers in
    // the last expert M-group); all their L1 N tasks must be issued first.
    const int num_first_l2_wave_m_blocks =
        math::constexpr_ceil_div(num_clusters, num_l2_n_clusters) + (max_group_m - 1);
    const int num_l1_warmup_clusters_for_first_l2_wave = math::constexpr_ceil_div(
        num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);

    // When each M block has more L1 tasks than L2 tasks, the interleaved schedule
    // leaves `(num_l1_pair_n_blocks - num_l2_pair_n_blocks)` extra L1 tasks behind
    // per M block. To avoid deadlock, no L2 task for an M block (or its `max_group_m`
    // swizzled chunk) should be scheduled before those L1 tasks have been issued.
    const int num_interleave_cluster_diff_per_m_block =
        num_l1_n_clusters > num_l2_n_clusters ? num_l1_n_clusters - num_l2_n_clusters : 0;
    const int trailing_m_blocks = num_total_m_blocks > 0 ? num_total_m_blocks - 1 : 0;
    const int num_warmup_waves_for_interleave_schedule = math::constexpr_ceil_div(
        max_group_m * num_l1_n_clusters + trailing_m_blocks * num_interleave_cluster_diff_per_m_block,
        num_clusters) + 1;

    // TODO: may delay combine NVLink
    return cute::max(num_l1_warmup_clusters_for_first_l2_wave, num_warmup_waves_for_interleave_schedule);
}

// Host-side ring capacity helper for the MegaMoE schedule.
CUTLASS_HOST_DEVICE constexpr int get_num_max_live_pool_blocks(
    const int& num_total_m_blocks,
    const int& num_sms,
    const int& hidden,
    const int& intermediate_hidden,
    const bool& is_gated_l1 = true) {
    constexpr int kMegaMoEBlockN = 128;
    constexpr int kNumCTAsPerCluster = 2;
    constexpr int kMaxSwizzleGroupM = 4;

    const int l1_shape_n = is_gated_l1 ? intermediate_hidden * 2 : intermediate_hidden;
    DG_UNIFIED_ASSERT(l1_shape_n % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    DG_UNIFIED_ASSERT(hidden % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    const int num_clusters = num_sms / kNumCTAsPerCluster;
    const int num_l1_n_clusters = l1_shape_n / (kNumCTAsPerCluster * kMegaMoEBlockN);
    const int num_l2_n_clusters = hidden / (kNumCTAsPerCluster * kMegaMoEBlockN);
    const int num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
    const int num_l1_waves = math::constexpr_ceil_div(num_l1_clusters, num_clusters);
    const int num_min_l1_warmup_waves = get_num_l1_warmup_waves(
        num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters, kMaxSwizzleGroupM);
    const int num_l1_warmup_waves = cute::min(num_min_l1_warmup_waves, num_l1_waves);
    const int num_l1_warmup_clusters = cute::min(num_l1_warmup_waves * num_clusters, num_l1_clusters);
    const int num_live_blocks_after_warmup = math::constexpr_ceil_div(num_l1_warmup_clusters, num_l1_n_clusters);

    // Conservative closed-form bound for the L2/L1 alternating tail. If L1 advances faster in
    // M-block space (B1 < B2), live blocks can grow by about total_m_blocks * (B2 - B1) / B2.
    // Add one global-wave margin plus `kMaxSwizzleGroupM - 1` for intra-expert N-outer swizzling.
    const int frontier_growth = num_l2_n_clusters > num_l1_n_clusters ?
        math::constexpr_ceil_div(
            num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters) : 0;
    const int wave_margin = math::constexpr_ceil_div(
        num_clusters, cute::min(num_l1_n_clusters, num_l2_n_clusters)) + (kMaxSwizzleGroupM - 1);
    return cute::min(num_total_m_blocks, num_live_blocks_after_warmup + frontier_growth + wave_margin);
}

// Computation phase for the current block
enum class BlockPhase : uint32_t {
    None = 0,
    Linear1 = 1,
    Linear2 = 2,
    SharedLinear1 = 3,
    SharedLinear2 = 4
};

CUTLASS_HOST_DEVICE constexpr uint32_t vertical_claims(uint32_t rows) {
    return (rows + 1u) / 2u;
}

CUTLASS_HOST_DEVICE constexpr uint32_t vertical_row(uint32_t claim, uint32_t rows) {
    return claim * 2u + uint32_t(claim * 2u + 1u < rows);
}

CUTLASS_HOST_DEVICE constexpr uint32_t packed_extent(uint32_t rows) {
    return (rows << 16) | vertical_claims(rows);
}

struct ExpertScaleLayout {
    static constexpr uint32_t kRows = 128;
    uint32_t words_per_row;

    CUTLASS_HOST_DEVICE constexpr uint32_t column(uint32_t page, uint32_t word) const {
        return page * words_per_row + word;
    }

    CUTLASS_HOST_DEVICE constexpr uint32_t offset(uint32_t page, uint32_t row, uint32_t word) const {
        const auto base = column(page + row / kRows, word) * kRows;
        const auto lane = (row & 31u) * 4u + (row % kRows) / 32u;
        return base + lane;
    }
};

struct ExpertPlan {
    uint32_t tokens;

    CUTLASS_HOST_DEVICE constexpr uint32_t rows() const {
        return tokens / 256u + tokens % 256u / 128u + math::constexpr_ceil_div(tokens % 128u, 64u);
    }

    CUTLASS_HOST_DEVICE constexpr uint32_t claims() const {
        return vertical_claims(rows());
    }

    CUTLASS_HOST_DEVICE constexpr bool pair_short_tail() const {
        const auto remaining = tokens % 512u;
        return (remaining > 192u and remaining < 256u) or (remaining > 320u and remaining < 384u);
    }

    CUTLASS_HOST_DEVICE constexpr uint32_t row(uint32_t claim) const {
        if (pair_short_tail() and claim >= tokens / 512u)
            return claim * 2u;
        return vertical_row(claim, rows());
    }

    CUTLASS_HOST_DEVICE constexpr uint32_t leading_rows(uint32_t row) const {
        if (pair_short_tail() and row >= tokens / 512u * 2u)
            return row == tokens / 512u * 2u + 2u ? 64u : 0u;
        if ((row & 1u) == 0)
            return 0;
        if (row <= tokens / 256u)
            return 256u;
        return row == tokens / 256u + 1u and tokens % 256u >= 128u ? 128u : 64u;
    }

    CUTLASS_HOST_DEVICE constexpr uint32_t offset(uint32_t row) const {
        const auto full = tokens / 256u;
        if (row <= full)
            return row * 256u;
        const auto tail = tokens % 256u;
        const auto first = tail >= 128u ? 128u : 64u;
        return full * 256u + math::constexpr_min(tail, first + (row - full - 1u) * 64u);
    }

    CUTLASS_HOST_DEVICE constexpr uint32_t in_tile(uint32_t token_idx) const {
        if (token_idx / 256u < tokens / 256u)
            return token_idx % 256u;
        if (token_idx / 128u < tokens / 128u)
            return token_idx % 128u;
        return token_idx % 64u;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t store_row(uint32_t index, uint32_t width, uint32_t group_start,
                                                           uint32_t group, uint32_t bank, bool handoff) {
        const auto start = handoff ? (bank ? group * width : 256u - (group + 1u) * width) : group_start;
        const auto stride = static_cast<int>(width) * (handoff ? (bank ? 2 : -2) : 1);
        return static_cast<uint32_t>(static_cast<int>(start) + stride * static_cast<int>(index));
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t handoff_stores(uint32_t width, uint32_t overlap) {
        return math::constexpr_ceil_div(overlap, width * 2u);
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t epilogue_span(uint32_t valid_rows) {
        return valid_rows > 128u ? 128u : valid_rows > 64u ? 64u : 32u;
    }
};

template <uint32_t BlockM, uint32_t PageM>
CUTLASS_HOST_DEVICE constexpr uint32_t expert_extent(uint32_t tokens) {
    static_assert(BlockM % PageM == 0);
    const auto pages = math::constexpr_ceil_div(tokens, PageM);
    if constexpr (BlockM == 256 and PageM == 64)
        return (pages << 16) | ExpertPlan{tokens}.claims();
    const auto rows = math::constexpr_ceil_div(tokens, BlockM);
    return (pages << 16) | vertical_claims(rows);
}

struct PairedClaim {
    uint32_t claim, column, claim_end;
};

template <uint32_t LocalN>
CUTLASS_HOST_DEVICE constexpr PairedClaim paired_claim(uint32_t start, uint32_t claims, uint32_t linear,
                                                        uint32_t column, uint32_t domain) {
    const uint32_t base = start & 0xffffu;
    uint32_t claim = linear - base;
    uint32_t claim_end = linear + 1u;
    if ((claim | 1u) < claims) {
        const auto ticket = (claim & 1u) * LocalN + column;
        claim_end = base + (claim | 1u) + 1u;
        claim = (claim & ~1u) + (ticket & 1u);
        column = ticket >> 1;
    }
    return {claim, domain * LocalN + column, claim_end};
}

struct PairedTile {
    uint32_t row, column, pool, claim_end;
};

template <uint32_t LocalN, uint32_t PagesPerTile = 1>
CUTLASS_HOST_DEVICE constexpr PairedTile paired_tile(uint32_t start, uint32_t rows, uint32_t linear,
                                                      uint32_t column, uint32_t domain) {
    const auto ticket = paired_claim<LocalN>(start, vertical_claims(rows), linear, column, domain);
    const auto row = vertical_row(ticket.claim, rows);
    return {row, ticket.column, (start >> 16) + row * PagesPerTile, ticket.claim_end};
}

static constexpr uint32_t kExpertStripe = 14;

struct ExpertStripeRotation {
    uint32_t split = 0, single_at_two = 0, single_at_three = 0, single_at_four = 0;
    bool extend_first = false;

    CUTLASS_HOST_DEVICE static constexpr uint32_t stripe_bit(uint32_t index) {
        return index < 32u ? 1u << (index & 31u) : 0u;
    }

    CUTLASS_HOST_DEVICE constexpr void record(uint32_t end, uint32_t claims) {
        if (end == kExpertStripe + 1u and claims >= 3u)
            extend_first = true;
        const auto stripe = (end + 1u) / kExpertStripe;
        const auto offset = end + 1u - stripe * kExpertStripe;
        const auto bit = stripe_bit(stripe);
        if (claims >= 2u and offset == claims)
            split |= bit;
        if (claims == 1u and offset == 3u)
            single_at_two |= bit;
        if (claims == 1u and offset == 4u)
            single_at_three |= bit;
        if (claims == 1u and offset == 5u)
            single_at_four |= bit;
    }

    CUTLASS_HOST_DEVICE constexpr uint32_t distance(uint32_t stripe) const {
        const auto bit = stripe_bit(stripe) & split;
        return (single_at_two & bit) ? 2u : (single_at_three & bit) ? 3u : (single_at_four & bit) ? 4u : 0u;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t stripe_for(uint32_t claim) {
        return (claim + 2u) / kExpertStripe;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t remap(uint32_t claim, uint32_t distance) {
        const auto position = claim + 2u - stripe_for(claim) * kExpertStripe;
        if (position >= 1u and position <= distance + 1u)
            return position == 1u ? claim + distance : claim - 1u;
        return claim;
    }
};

struct ExpertQueueTicket {
    bool linear1;
    uint32_t index;
};

template <uint32_t FirstN, uint32_t SecondN>
CUTLASS_HOST_DEVICE constexpr ExpertQueueTicket expert_queue_ticket(uint32_t ticket, uint32_t claims, bool dense) {
    static_assert(FirstN >= SecondN);
    constexpr uint32_t grain = 32u;
    const auto total = claims * FirstN;
    const auto minimum = claims * (FirstN - SecondN) + (kExpertStripe + 1u) * SecondN + grain;
    const auto lead = cute::max(minimum, math::constexpr_ceil_div(4u * total, 5u));
    const auto interleaved = dense and total > lead ? (total - lead) / grain * grain : 0u;
    const auto warmup = total - interleaved;
    if (ticket < warmup)
        return {true, ticket};
    const auto offset = ticket - warmup;
    if (offset >= 2u * interleaved)
        return {false, ticket - total};
    const auto local = offset / (2u * grain) * grain + offset % grain;
    const bool first = offset % (2u * grain) >= grain;
    return {first, first ? warmup + local : local};
}

CUTLASS_HOST_DEVICE constexpr uint32_t dense_expert_priority(uint32_t tiles) {
    return tiles > 4u ? tiles : uint32_t(tiles != 0u);
}

template <uint32_t LocalN, uint32_t Width, uint32_t Run>
CUTLASS_HOST_DEVICE constexpr PairedClaim stripe_claim(uint32_t base, uint32_t linear, uint32_t column,
                                                       uint32_t domain, uint32_t total) {
    if (base + Width > total)
        return {linear, domain * LocalN + column, linear + 1u};
    const auto ticket = (linear - base) * LocalN + column;
    constexpr auto covered = LocalN / Run * Run;
    if (ticket < covered * Width) {
        const auto col = ticket / (Width * Run) * Run + ticket % Run;
        return {base + (ticket / Run) % Width, domain * LocalN + col, base + Width};
    }
    return {base + ticket % Width, domain * LocalN + ticket / Width, base + Width};
}

template <uint32_t LocalN>
CUTLASS_HOST_DEVICE constexpr PairedClaim expert_claim(uint32_t linear, uint32_t column, uint32_t domain,
                                                       uint32_t total, bool extend_first = false) {
    if (extend_first and linear < 2u * kExpertStripe) {
        constexpr auto head = kExpertStripe + 1u;
        if (linear < head)
            return stripe_claim<LocalN, head, 1>(0, linear, column, domain, total);
        return stripe_claim<LocalN, kExpertStripe - 1u, 2>(head, linear, column, domain, total);
    }
    if (linear < kExpertStripe)
        return stripe_claim<LocalN, kExpertStripe, 1>(0, linear, column, domain, total);
    const auto base = linear / kExpertStripe * kExpertStripe;
    return stripe_claim<LocalN, kExpertStripe, 2>(base, linear, column, domain, total);
}

CUTLASS_HOST_DEVICE constexpr PairedTile expert_tile(uint32_t start, ExpertPlan plan, PairedClaim ticket) {
    const auto row = plan.row(ticket.claim - (start & 0xffffu));
    return {row, ticket.column, (start >> 16) + plan.offset(row) / 64u, ticket.claim_end};
}

CUTLASS_HOST_DEVICE constexpr int paired_epilogue_stages(int block_m) {
    return block_m == 64 ? 4 : block_m == 256 ? 2 : 3;
}

CUTLASS_HOST_DEVICE constexpr int paired_barrier_bytes(int block_m) {
    return (paired_epilogue_stages(block_m) - 2) * 2 * sizeof(uint64_t);
}

CUTLASS_HOST_DEVICE constexpr uint32_t paired_warmup_waves(uint32_t required, uint32_t total) {
    return cute::max(required, math::constexpr_ceil_div(2u * total, 3u));
}

CUTLASS_HOST_DEVICE constexpr uint32_t paired_startup_experts(uint32_t clusters, uint32_t columns) {
    return math::constexpr_ceil_div(4u * clusters, columns);
}

CUTLASS_HOST_DEVICE constexpr bool paired_startup_candidate(uint32_t tokens) {
    return tokens > 0 and tokens <= 16;
}

template <bool kHasSharedExperts, bool kWide = false>
struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t local_expert_idx;
    uint16_t m_block_idx;
    uint16_t num_m_blocks;
    uint32_t n_cluster_idx;
    uint32_t pool_block_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;

    CUTLASS_HOST_DEVICE
    TaskInfo(): TaskInfo(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0, 0) {}

    CUTLASS_HOST_DEVICE
    TaskInfo(const BlockPhase& block_phase,
             const uint32_t& local_expert_idx,
             const uint32_t& m_block_idx,
             const uint32_t& pair_n_block_idx,
             const uint32_t& pool_block_idx,
             const uint32_t& valid_m,
             const uint32_t& shape_n,
             const uint32_t& shape_k,
             const uint32_t& num_m_blocks = 1,
             const uint32_t& leading_m = 0):
        block_phase(block_phase),
        local_expert_idx(kWide ? local_expert_idx | (leading_m << 16) : local_expert_idx),
        m_block_idx(static_cast<uint16_t>(m_block_idx)),
        num_m_blocks(static_cast<uint16_t>(num_m_blocks)),
        n_cluster_idx(pair_n_block_idx),
        pool_block_idx(pool_block_idx),
        valid_m(valid_m), shape_n(shape_n), shape_k(shape_k) {}

    CUTLASS_DEVICE
    uint32_t is_valid() const {
        return (block_phase != BlockPhase::None);
    }

    CUTLASS_DEVICE
    uint32_t get_umma_aligned_valid_m() const {
        return math::align(valid_m, 16u);
    }

    CUTLASS_DEVICE uint32_t is_shared() const {
        return kHasSharedExperts ? (block_phase > BlockPhase::Linear2) : false;
    }

    CUTLASS_HOST_DEVICE bool shares_weight() const {
        return kWide ? leading_m() != 0 : (m_block_idx & 1u) != 0;
    }

    CUTLASS_HOST_DEVICE uint32_t expert_id() const {
        return kWide ? local_expert_idx & 0xffffu : local_expert_idx;
    }

    CUTLASS_HOST_DEVICE uint32_t leading_m() const {
        return kWide ? local_expert_idx >> 16 : 0u;
    }

    CUTLASS_HOST_DEVICE uint32_t max_rows() const {
        return cute::max(leading_m(), valid_m);
    }

    CUTLASS_HOST_DEVICE bool use_extra_act_slot() const {
        return kWide and leading_m() == 256u and valid_m <= 64u;
    }

    CUTLASS_HOST_DEVICE TaskInfo first_in_pair(uint32_t block_m, uint32_t pages_per_tile = kWide ? 4u : 1u) const {
        auto first = *this;
        if (shares_weight()) {
            -- first.m_block_idx;
            first.pool_block_idx -= kWide ? leading_m() / 64u : pages_per_tile;
            first.valid_m = kWide ? leading_m() : block_m;
            first.local_expert_idx = expert_id();
        }
        return first;
    }
};

DG_STATIC_ASSERT(sizeof(sched::TaskInfo<true>) == sizeof(sched::TaskInfo<false>), "Invalid layout");

#if defined(__CUDACC__) or defined(__CLION_IDE__)

// Each finished L1 N block toggles its bit in `l2_full_mask`, so L2 K blocks can start as soon as they are fed
// NOTES: the mask parity per ring generation relies on the ring capacity, see `get_num_max_live_pool_blocks`
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2,
          bool kUseMask = (L1_SHAPE_N / BLOCK_N <= 64)>
struct L2KBlockDependency;

template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t L1_OUT_BLOCK_N>
struct L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, L1_OUT_BLOCK_N, true> {
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1BlockNsPerL2KBlock = BLOCK_K / L1_OUT_BLOCK_N;
    static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    DG_STATIC_ASSERT(kNumL1BlockNs <= 64, "Too many L1 N blocks for the L2 readiness mask");
    DG_STATIC_ASSERT(BLOCK_K % L1_OUT_BLOCK_N == 0, "Invalid L1/L2 shape relationship");

    const uint64_t* mask_ptr;
    uint64_t expected_mask, pending_mask = kFullMask;

    CUTLASS_DEVICE L2KBlockDependency(const uint64_t* mask_ptr, const uint32_t& generation_idx):
        mask_ptr(mask_ptr), expected_mask(generation_idx & 1 ? 0ull : kFullMask) {}

    CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
    }

    // Non-blocking release: toggling the bit of generation `generation_idx` is +bit (even) or -bit (odd)
    CUTLASS_DEVICE static void arrive_async(const uint64_t* mask_ptr, const uint32_t& n_block_idx, const uint32_t& generation_idx) {
        const uint64_t bit = 1ull << n_block_idx;
        ptx::red_async_add_rel_gpu(mask_ptr, generation_idx & 1 ? 0ull - bit : bit);
    }

    // Re-read the mask only when the K block is not fed yet
    CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << (k_block_idx * kNumL1BlockNsPerL2KBlock);
        if (pending_mask & k_block_mask) {
            do {
                pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;
            } while (pending_mask & k_block_mask);
            asm volatile("fence.proxy.async.global;" ::: "memory");
        }
    }
};

// Wider intermediates cannot fit one bit per L1 N block in the readiness word.
// Reuse that word as a cumulative completion counter and wait for the entire L1
// result, as in the original ring protocol. L2 empty counts prevent producers
// from overwriting this generation before all L2 consumers have finished.
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t L1_OUT_BLOCK_N>
struct L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, L1_OUT_BLOCK_N, false> {
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_K % L1_OUT_BLOCK_N == 0, "Invalid L1/L2 shape relationship");

    const uint64_t* count_ptr;
    uint64_t expected_count;
    bool ready = false;

    CUTLASS_DEVICE L2KBlockDependency(const uint64_t* count_ptr, const uint32_t& generation_idx):
        count_ptr(count_ptr), expected_count((static_cast<uint64_t>(generation_idx) + 1) * kNumL1BlockNs) {}

    CUTLASS_DEVICE static void arrive(const uint64_t* count_ptr, const uint32_t&) {
        ptx::red_add_rel(count_ptr, uint64_t{1});
    }

    CUTLASS_DEVICE static void arrive_async(const uint64_t* count_ptr, const uint32_t&, const uint32_t&) {
        ptx::red_async_add_rel_gpu(count_ptr, uint64_t{1});
    }

    CUTLASS_DEVICE void wait(const uint32_t&) {
        if (not ready) {
            while (ptx::ld_acq_gpu(count_ptr) < expected_count) {}
            asm volatile("fence.proxy.async.global;" ::: "memory");
            ready = true;
        }
    }
};

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumRingBlocks, uint32_t kNumLocalityDomains,
          uint32_t kNumSharedExperts = 0,
          bool kEnableLPTSwizzle = false,
          bool kL1Lead = false,
          bool kPairTasks = false,
          uint32_t kPageM = BLOCK_M,
          uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
          uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
          uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
          uint32_t kNumL1Clusters = kNumL1BlockNs / 2,
          uint32_t kNumL2Clusters = kNumL2BlockNs / 2>
struct MegaMoEScheduler {
    static constexpr bool kHasShared = kNumSharedExperts > 0;
    static constexpr bool kWide = kPairTasks and BLOCK_M == 256 and kPageM == 64;
    static constexpr uint32_t kSwizzleGroupM = kWide ? kExpertStripe + 1u : kPairTasks ? 2u :
                                               (kEnableLPTSwizzle and not kHasShared) ? 4u : 1u;
    static_assert(not kPairTasks or (kEnableLPTSwizzle and not kHasShared and not kL1Lead and
                                    kNumExpertsPerLane <= 2 and kNumRingBlocks < 65536u));
    // The L1 lead coverage assumes one M block per L2 chunk
    DG_STATIC_ASSERT(not (kL1Lead and kEnableLPTSwizzle), "The L1 lead needs the linear expert order");
    static constexpr uint32_t SHARED_L1_SHAPE_N = L1_SHAPE_N * kNumSharedExperts;
    static constexpr uint32_t SHARED_L1_SHAPE_K = L1_SHAPE_K;
    static constexpr uint32_t SHARED_L2_SHAPE_N = L2_SHAPE_N;
    static constexpr uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts;
    using task_info_t = TaskInfo<kHasShared, kWide>;

    DG_STATIC_ASSERT(L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");

    // NOTES: N block counts must be even so that 2 adjacent CTAs in a cluster
    // always land on the same m_block_idx with n_block_idx differing by 1
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumRingBlocks > 0, "Invalid ring buffer config");

    // Workspace
    const layout::Workspace& workspace;

    // Scheduler configs
    static constexpr uint32_t kNumScheduleStages = 2;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t sched_stage_idx = 0;
    uint32_t sched_phase = 0;
    Barrier* task_info_full_barriers = nullptr;
    Barrier* task_info_empty_barriers = nullptr;
    task_info_t* task_infos = nullptr;

    // Pre-cached per-expert token counts and (when LPT is active) sorted physical expert IDs.
    // Layout: slot (i * 32 + lane_idx) holds its token count and physical local_expert_idx.
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};
    uint32_t stored_expert_id[kNumExpertsPerLane] = {};
    uint32_t paired_ends[kNumExpertsPerLane] = {};
    uint32_t paired_split = 0;
    uint32_t stripe_distance = 0;
    bool extend_first = false;
    bool dense_schedule = false;
    uint32_t num_total_m_blocks = 0;

    // Per-scheduler warmup waves; all CTA-pair schedulers together form one global wave.
    static constexpr uint32_t kNumSchedL1WavesDone = 0xffffffffu;
    uint32_t num_sched_l1_waves = 0;

    // `kL1Lead` unless L1-first or the ring wraps: no warmup waves, `get_next_task` keeps the L1 claims one L2 wave ahead
    bool use_l1_lead = false;

    // Locality domain affinity. When a queue is drained, we try work stealing to ensure load balancing.
    // But when there are few tasks, we disable work stealing to avoid cross-die latency.
    static constexpr uint32_t kNumMinStealWaves = 2;
    DG_STATIC_ASSERT(kNumLocalityDomains == 1 or kNumLocalityDomains == kNumDeviceLocalityDomains, "Invalid locality domain count");
    DG_STATIC_ASSERT(kNumL1Clusters % kNumLocalityDomains == 0 and kNumL2Clusters % kNumLocalityDomains == 0, "Each domain must take whole clusters");
    uint32_t sm_locality_domain_idx = 0;

    CUTLASS_DEVICE explicit MegaMoEScheduler(const layout::Workspace& workspace):
        workspace(workspace) {}

    CUTLASS_DEVICE MegaMoEScheduler(const layout::Workspace& workspace,
                                    Barrier* task_info_full_barriers,
                                    Barrier* task_info_empty_barriers,
                                    task_info_t* task_infos):
        workspace(workspace),
        task_info_full_barriers(task_info_full_barriers),
        task_info_empty_barriers(task_info_empty_barriers),
        task_infos(task_infos) {}

    CUTLASS_DEVICE void advance_sched_pipeline() {
        DG_STATIC_ASSERT(kNumScheduleStages == 2, "Invalid stages");
        sched_stage_idx ^= 1;
        sched_phase ^= sched_stage_idx == 0;
    }

    CUTLASS_DEVICE bool get_next_task(task_info_t& task_info) {
        task_info_full_barriers[sched_stage_idx].wait(sched_phase);
        // Acquire loads, so the slot release cannot be performed before the reads complete
        DG_STATIC_ASSERT(sizeof(task_info_t) == 2 * sizeof(uint4), "Invalid task info size");
        const auto slot = reinterpret_cast<const uint4*>(task_infos + sched_stage_idx);
        auto dst = reinterpret_cast<uint4*>(&task_info);
        dst[0] = ptx::ld_acquire_cta_shared(slot);
        dst[1] = ptx::ld_acquire_cta_shared(slot + 1);
        advance_sched_pipeline();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        task_info_empty_barriers[sched_stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& slot_idx) const {
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (slot_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, slot_idx % 32);
    }

    CUTLASS_DEVICE uint32_t get_expert_id(const uint32_t& slot_idx) const {
        if constexpr (not kEnableLPTSwizzle)
            return slot_idx;
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (slot_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_expert_id[i] : valid_value;
        }
        return ptx::exchange(valid_value, slot_idx % 32);
    }

    // Get pool block offset for a given slot index from the per-lane token count array.
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& slot_idx) const {
        uint32_t num_blocks = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < slot_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], kPageM);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    CUTLASS_DEVICE uint32_t get_num_total_pool_blocks() const {
        return get_pool_block_offset(kNumExpertsPerRank);
    }

    CUTLASS_DEVICE void fetch_expert_recv_count() {
        const uint32_t lane_idx = ptx::get_lane_idx();
        uint32_t raw_tokens[kNumExpertsPerLane] = {};
        uint32_t num_m_blocks[kNumExpertsPerLane] = {};
        uint32_t lane_max_nb = 0u;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + lane_idx;
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                } while (static_cast<uint32_t>(value >> 32) != kNumSMs * kNumRanks);
            }
            raw_tokens[i] = static_cast<uint32_t>(value);
            stored_num_tokens_per_expert[i] = raw_tokens[i];
            stored_expert_id[i] = expert_idx;
            if constexpr (kEnableLPTSwizzle and not kHasShared and kNumExpertsPerRank <= 64u and kNumExpertsPerRank > 1u) {
                num_m_blocks[i] = kWide ? ExpertPlan{raw_tokens[i]}.rows() : math::ceil_div(raw_tokens[i], BLOCK_M);
                lane_max_nb = cute::max(lane_max_nb, num_m_blocks[i]);
            }
        }
        __syncwarp();

        // Dynamic LPT expert ordering: order slots by descending `num_m_blocks` (expert index within a bucket) only
        // when multi-block routing skew is present (`max_m_blocks >= 3`), incurring zero overhead on decode or
        // balanced loads. One ballot per occupied bucket and register half: each slot takes the k-th set bit of the
        // ballot that covers it, which keeps the code small (all dispatch warps inline it).
        if constexpr (kEnableLPTSwizzle and not kHasShared and kNumExpertsPerRank <= 64u and kNumExpertsPerRank > 1u) {
            uint32_t max_m_blocks = __reduce_max_sync(0xffffffffu, lane_max_nb);
            if (max_m_blocks >= 3u) {
                if constexpr (kWide and kNumExpertsPerRank > kExpertStripe) {
                    uint32_t experts_with_full_page = 0;
                    #pragma unroll
                    for (uint32_t part = 0; part < kNumExpertsPerLane; ++ part)
                        experts_with_full_page += uint32_t(raw_tokens[part] >= kPageM);
                    dense_schedule = __reduce_add_sync(0xffffffffu, experts_with_full_page) > kExpertStripe;
                    if (dense_schedule) {
                        lane_max_nb = 0;
                        #pragma unroll
                        for (uint32_t part = 0; part < kNumExpertsPerLane; ++ part) {
                            num_m_blocks[part] = dense_expert_priority(num_m_blocks[part]);
                            lane_max_nb = cute::max(lane_max_nb, num_m_blocks[part]);
                        }
                        max_m_blocks = __reduce_max_sync(0xffffffffu, lane_max_nb);
                    }
                }
                if constexpr (kPairTasks) {
                    constexpr auto limit = paired_startup_experts(kNumSMs / 2, kNumL1Clusters);
                    constexpr auto priority = kNumRingBlocks + 1u;
                    uint32_t preceding = 0;
                    #pragma unroll
                    for (uint32_t part = 0; part < kNumExpertsPerLane; ++ part) {
                        const bool candidate = paired_startup_candidate(raw_tokens[part]);
                        const auto mask = __ballot_sync(0xffffffffu, candidate);
                        const auto position = preceding + __popc(mask & ((1u << lane_idx) - 1u));
                        if (candidate and position < limit)
                            num_m_blocks[part] = priority;
                        preceding += __popc(mask);
                    }
                    if (preceding != 0)
                        max_m_blocks = priority;
                }
                // Position of the k-th (0-based) set bit: binary search on the popcount of the mask's low bits
                const auto get_kth_set_bit = [](const uint32_t& mask, const uint32_t& k) {
                    uint32_t pos = 0;
                    #pragma unroll
                    for (uint32_t step = 16; step > 0; step /= 2)
                        pos += __popc(mask & ((1u << (pos + step)) - 1u)) <= k ? step : 0u;
                    return pos;
                };
                uint32_t src_lane[kNumExpertsPerLane] = {}, src_half[kNumExpertsPerLane] = {};
                uint32_t selected_masks[kNumExpertsPerLane] = {};
                uint32_t num_slotted = 0;
                // Visit only occupied buckets, so the loop is bounded by the local expert count, not by `max_m_blocks`
                for (uint32_t b = max_m_blocks, has_bucket = 1u; has_bucket; ) {
                    uint32_t lane_next = 0u;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                        const bool is_valid = i * 32u + lane_idx < kNumExpertsPerRank;
                        const uint32_t mask = __ballot_sync(0xffffffffu, is_valid and num_m_blocks[i] == b);
                        const uint32_t num_in_mask = __popc(mask);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumExpertsPerLane; ++ j) {
                            const uint32_t slot = j * 32u + lane_idx;
                            if (slot >= num_slotted and slot < num_slotted + num_in_mask) {
                                if constexpr (kWide) {
                                    src_lane[j] = slot - num_slotted;
                                    selected_masks[j] = mask;
                                } else {
                                    src_lane[j] = get_kth_set_bit(mask, slot - num_slotted);
                                }
                                src_half[j] = i;
                            }
                        }
                        num_slotted += num_in_mask;
                        // Next bucket: the largest block count below `b`, offset by one so that 0 means none
                        if (is_valid and num_m_blocks[i] < b)
                            lane_next = cute::max(lane_next, num_m_blocks[i] + 1u);
                    }
                    const uint32_t next = __reduce_max_sync(0xffffffffu, lane_next);
                    has_bucket = next > 0u;
                    b = next - 1u;
                }
                #pragma unroll
                for (uint32_t j = 0; j < kNumExpertsPerLane; ++ j) {
                    if constexpr (kWide)
                        src_lane[j] = get_kth_set_bit(selected_masks[j], src_lane[j]);
                    uint32_t num_tokens = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                        const uint32_t value = __shfl_sync(0xffffffffu, raw_tokens[i], src_lane[j]);
                        num_tokens = src_half[j] == i ? value : num_tokens;
                    }
                    if (j * 32u + lane_idx < kNumExpertsPerRank) {
                        stored_expert_id[j] = src_half[j] * 32u + src_lane[j];
                        stored_num_tokens_per_expert[j] = num_tokens;
                    }
                }
                __syncwarp();
            }
        }

        if constexpr (not kPairTasks)
            num_total_m_blocks = get_num_total_pool_blocks();
    }

    // CTA pairs in this scheduler's locality domain, counted by every leader CTA during dispatch. The launched SMs
    // can split unevenly across the domains, so this is not always `kNumSMs / 2 / kNumLocalityDomains`.
    CUTLASS_DEVICE uint32_t get_num_domain_clusters() const {
        if constexpr (kNumLocalityDomains == 1) {
            return kNumSMs / 2;
        } else {
            uint32_t num_domain_clusters = 0;
            if (ptx::get_lane_idx() == 0) {
                const auto count_ptr = workspace.get_sched_cluster_count_ptr();
                uint32_t num_clusters;
                do {
                    num_clusters = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumLocalityDomains; ++ i) {
                        const auto count = ptx::ld_acq(count_ptr + i);
                        num_clusters += count;
                        num_domain_clusters = i == sm_locality_domain_idx ? count : num_domain_clusters;
                    }
                } while (num_clusters != kNumSMs / 2);
            }
            return ptx::exchange(num_domain_clusters, 0);
        }
    }

    CUTLASS_DEVICE void init_l1_schedule() {
        if constexpr (kPairTasks) {
            ExpertStripeRotation rotation;
            uint32_t prefix = 0;
            #pragma unroll
            for (uint32_t part = 0; part < kNumExpertsPerLane; ++ part) {
                const auto extent = expert_extent<BLOCK_M, kPageM>(stored_num_tokens_per_expert[part]);
                paired_ends[part] = prefix + math::warp_inclusive_sum(extent, ptx::get_lane_idx());
                if constexpr (kWide)
                    rotation.record(paired_ends[part] & 0xffffu, extent & 0xffffu);
                prefix = ptx::exchange(paired_ends[part], 31);
                if (part == 0)
                    paired_split = prefix & 0xffffu;
            }
            num_total_m_blocks = prefix & 0xffffu;
            if constexpr (kWide) {
                rotation.split = __reduce_or_sync(0xffffffffu, rotation.split);
                rotation.single_at_two = __reduce_or_sync(0xffffffffu, rotation.single_at_two);
                rotation.single_at_three = __reduce_or_sync(0xffffffffu, rotation.single_at_three);
                rotation.single_at_four = __reduce_or_sync(0xffffffffu, rotation.single_at_four);
                stripe_distance = rotation.distance(ptx::get_lane_idx());
                extend_first = __any_sync(0xffffffffu, rotation.extend_first);
            }
        }
        if constexpr (kWide)
            return;
        // Each domain claims L1 tasks from its own queue, one per CTA pair and wave. Size the waves by this domain's
        // CTA pairs: with the even-split count, the smaller domain's L2 claims can catch up with its unclaimed L1
        // tasks, and every scheduler then waits in `get_next_task` with none left to claim them.
        const uint32_t num_wave_clusters = get_num_domain_clusters() * kNumLocalityDomains;
        const uint32_t num_total_l1_tasks = num_total_m_blocks * kNumL1Clusters;
        const uint32_t num_total_l1_waves = math::ceil_div(num_total_l1_tasks, num_wave_clusters);
        const uint32_t required_waves = get_num_l1_warmup_waves(
            num_total_m_blocks, num_wave_clusters, kNumL1Clusters, kNumL2Clusters, static_cast<int>(kSwizzleGroupM));
        const uint32_t min_l1_warmup_waves = kPairTasks ? paired_warmup_waves(required_waves, num_total_l1_waves) : required_waves;

        // Issue every L1 task before the first L2 task when little L1 work is left after the warmup waves:
        // at most one extra L1 wave, or `kMaxDecodeL1FirstExtraWaves` with decode tiles (`BLOCK_M <= 64`).
        // The last M blocks then start their L1 earlier, and their L1 -> L2 chain sets the tail. The extra
        // waves also hold back every L2 task and its combine writes, which costs more than it saves past the
        // cap (more M blocks per expert, or many local experts with a few tokens each). Larger loads keep the
        // interleaved order. With a ring slot for every pool block, no L1 task waits for an L2 task to free a slot.
        constexpr uint32_t kMaxDecodeL1FirstExtraWaves = 4;
        constexpr uint32_t kMaxL1FirstExtraWaves = BLOCK_M <= 64 ? kMaxDecodeL1FirstExtraWaves : 1;
        const bool is_l1_first = num_total_m_blocks <= kNumRingBlocks and
            num_total_l1_waves <= min_l1_warmup_waves + kMaxL1FirstExtraWaves;
        num_sched_l1_waves = is_l1_first ? num_total_l1_waves : cute::min(min_l1_warmup_waves, num_total_l1_waves);

        // Past the L1-first cap, still advance a short resident L1 tail, leaving a wave for L1/L2 overlap
        if (not is_l1_first and num_total_m_blocks <= kNumRingBlocks and num_total_l1_waves > 1 and
                num_total_l1_waves <= min_l1_warmup_waves + kNumScheduleStages)
            num_sched_l1_waves = cute::max(num_sched_l1_waves, cute::min(kNumScheduleStages + 1, num_total_l1_waves - 1));

        // An L1 task waits for its ring slot's previous M block, so the lead only runs when the ring does not wrap
        use_l1_lead = kL1Lead and not is_l1_first and num_total_m_blocks <= kNumRingBlocks;
        if (use_l1_lead)
            num_sched_l1_waves = 0;
    }

    template <uint32_t kNumClusters>
    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,
                                           const uint32_t& linear_m_block,
                                           const uint32_t& local_n_cluster_idx,
                                           const uint32_t& domain_idx,
                                           const uint32_t& shape_n,
                                           const uint32_t& shape_k,
                                           uint32_t* out_chunk_end_block = nullptr) const {
        constexpr uint32_t kNumLocalClusters = kNumClusters / kNumLocalityDomains;
        if constexpr (kPairTasks) {
            auto ticket = expert_claim<kNumLocalClusters>(linear_m_block, local_n_cluster_idx, domain_idx, num_total_m_blocks, extend_first);
            if constexpr (kWide) {
                const auto stripe = ExpertStripeRotation::stripe_for(ticket.claim);
                const auto distance = ptx::exchange(stripe_distance, stripe & 31u);
                ticket.claim = ExpertStripeRotation::remap(ticket.claim, stripe < 32u ? distance : 0u);
            }
            const auto claim = kWide ? ticket.claim : linear_m_block;
            const auto part = uint32_t(kNumExpertsPerLane == 2 and claim >= paired_split);
            const auto end = paired_ends[part];
            const auto mask = __ballot_sync(0xffffffffu, claim < (end & 0xffffu));
            const uint32_t owner = __ffs(mask) - 1;
            const auto tokens = ptx::exchange(stored_num_tokens_per_expert[part], owner);
            const auto expert = ptx::exchange(stored_expert_id[part], owner);
            const auto start = ptx::exchange(end, owner) - expert_extent<BLOCK_M, kPageM>(tokens);
            if constexpr (kWide) {
                const ExpertPlan plan{tokens};
                const auto tile = expert_tile(start, plan, ticket);
                if (out_chunk_end_block != nullptr)
                    *out_chunk_end_block = tile.claim_end;
                const auto valid_m = plan.offset(tile.row + 1u) - plan.offset(tile.row);
                return task_info_t(block_phase, expert, tile.row, tile.column, tile.pool, valid_m, shape_n, shape_k,
                                   plan.rows(), plan.leading_rows(tile.row));
            }
            const auto rows = math::ceil_div(tokens, BLOCK_M);
            const auto tile = paired_tile<kNumLocalClusters, BLOCK_M / kPageM>(start, rows, linear_m_block, local_n_cluster_idx, domain_idx);
            if (out_chunk_end_block != nullptr)
                *out_chunk_end_block = tile.claim_end;
            return task_info_t(block_phase, expert, tile.row, tile.column, tile.pool,
                               cute::min(tokens - tile.row * BLOCK_M, BLOCK_M), shape_n, shape_k, rows);
        }
        const uint32_t lane_idx = ptx::get_lane_idx();
        const uint32_t base_n_cluster = domain_idx * kNumLocalClusters + local_n_cluster_idx;

        task_info_t result(block_phase, 0, 0, base_n_cluster, linear_m_block, 0, shape_n, shape_k, 1);
        uint32_t chunk_end_block = linear_m_block + 1u;
        uint32_t block_offset = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            // Reduce whether task falls in this (optionally LPT-sorted) expert slot
            const uint32_t slot_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_pool_block_offset = block_offset + inclusive_num_m_blocks - num_m_blocks;
            const bool is_owner = slot_idx < kNumExpertsPerRank and
                linear_m_block >= lane_pool_block_offset and linear_m_block < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            // Exchange expert info (with locality-domain-preserving N-outer swizzle across up to `kSwizzleGroupM` M-blocks)
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                uint32_t owner_m_block_idx = linear_m_block - lane_pool_block_offset;
                uint32_t owner_n_cluster_idx = base_n_cluster;
                uint32_t owner_pool_block_idx = linear_m_block;
                uint32_t owner_chunk_end = linear_m_block + 1u;
                if constexpr (kSwizzleGroupM > 1u) {
                    constexpr uint32_t kGroupM = kSwizzleGroupM;
                    const uint32_t chunk_m_start = (owner_m_block_idx / kGroupM) * kGroupM;
                    const uint32_t chunk_m_size = is_owner ? cute::min(kGroupM, num_m_blocks - chunk_m_start) : 1u;
                    const uint32_t m_in_chunk = owner_m_block_idx - chunk_m_start;
                    const uint32_t task_in_chunk = m_in_chunk * kNumLocalClusters + local_n_cluster_idx;
                    owner_n_cluster_idx = domain_idx * kNumLocalClusters + (task_in_chunk / chunk_m_size);
                    owner_m_block_idx = chunk_m_start + (task_in_chunk % chunk_m_size);
                    owner_pool_block_idx = lane_pool_block_offset + owner_m_block_idx;
                    owner_chunk_end = lane_pool_block_offset + chunk_m_start + chunk_m_size;
                }
                const uint32_t owner_valid_m = is_owner ? cute::min(num_tokens - owner_m_block_idx * BLOCK_M, BLOCK_M) : 0u;
                const uint32_t phys_expert = kEnableLPTSwizzle ? stored_expert_id[i] : slot_idx;
                result.local_expert_idx = ptx::exchange(phys_expert, owner_lane_idx);
                result.m_block_idx = static_cast<uint16_t>(ptx::exchange(owner_m_block_idx, owner_lane_idx));
                result.num_m_blocks = static_cast<uint16_t>(ptx::exchange(num_m_blocks, owner_lane_idx));
                result.n_cluster_idx = ptx::exchange(owner_n_cluster_idx, owner_lane_idx);
                result.pool_block_idx = ptx::exchange(owner_pool_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
                chunk_end_block = ptx::exchange(owner_chunk_end, owner_lane_idx);
            }
            block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
        if (out_chunk_end_block != nullptr)
            *out_chunk_end_block = chunk_end_block;
        return result;
    }

    static CUTLASS_DEVICE uint32_t get_next_local_task_idx(const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx) {
        uint32_t result = 0;
        const auto [is_leader, leader_lane_idx] = cute::elect_one_leader_sync();
        if (is_leader)
            result = ptx::atomic_add(task_count_ptr + locality_domain_idx, 1u);
        return ptx::exchange(result, leader_lane_idx);
    }

    template <uint32_t kNumClusters>
    static CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx, const uint32_t& num_m_blocks,
                                                 uint32_t& m_block_idx, uint32_t& local_n_cluster_idx, uint32_t& domain_idx) {
        constexpr uint32_t kNumLocalClusters = kNumClusters / kNumLocalityDomains;
        const uint32_t task_idx = get_next_local_task_idx(task_count_ptr, locality_domain_idx);
        if (task_idx >= num_m_blocks * kNumLocalClusters)
            return false;
        m_block_idx = task_idx / kNumLocalClusters;
        local_n_cluster_idx = task_idx % kNumLocalClusters;
        domain_idx = locality_domain_idx;
        return true;
    }

    template <uint32_t kNumClusters>
    CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* task_count_ptr, const uint32_t& num_m_blocks,
                                          uint32_t& m_block_idx, uint32_t& local_n_cluster_idx, uint32_t& domain_idx) const {
        if (get_next_task_idx<kNumClusters>(task_count_ptr, sm_locality_domain_idx, num_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))
            return true;
        return kNumLocalityDomains > 1 and (kPairTasks or num_m_blocks * kNumClusters >= kNumMinStealWaves * (kNumSMs / 2)) and
               get_next_task_idx<kNumClusters>(task_count_ptr, sm_locality_domain_idx ^ 1, num_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx);
    }

    CUTLASS_DEVICE task_info_t get_next_task() {
        if constexpr (kWide) {
            static_assert(kNumLocalityDomains == 1u);
            const auto index = get_next_local_task_idx(workspace.get_l1_task_count_ptr(), 0u);
            if (index >= num_total_m_blocks * (kNumL1Clusters + kNumL2Clusters))
                return task_info_t();
            const auto task = expert_queue_ticket<kNumL1Clusters, kNumL2Clusters>(index, num_total_m_blocks, dense_schedule);
            if (task.linear1)
                return create_task<kNumL1Clusters>(BlockPhase::Linear1, task.index / kNumL1Clusters,
                                                  task.index % kNumL1Clusters, 0u, L1_SHAPE_N, L1_SHAPE_K);
            return create_task<kNumL2Clusters>(BlockPhase::Linear2, task.index / kNumL2Clusters,
                                              task.index % kNumL2Clusters, 0u, L2_SHAPE_N, L2_SHAPE_K);
        }
        return get_next_regular_task();
    }

    CUTLASS_DEVICE task_info_t get_next_regular_task() {
        uint32_t m_block_idx, local_n_cluster_idx, domain_idx;
        while (true) {
            bool want_l1 = num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves;

            // L1 lead: claim L2 only if all domains' L1 claims cover the next L2 wave (L2 never waits on an unclaimed L1);
            // else claim L1, from this domain if short, else from the shortest one
            uint32_t l1_domain_idx = sm_locality_domain_idx;
            if (use_l1_lead) {
                // Decide on one lane, then broadcast `want_l1` (bit 31) | L1 domain in one shuffle
                constexpr uint32_t kNumLocalL1Clusters = kNumL1Clusters / kNumLocalityDomains;
                constexpr uint32_t kNumLocalL2Clusters = kNumL2Clusters / kNumLocalityDomains;
                uint32_t decision = 0;
                if (ptx::get_lane_idx() == 0) {
                    uint32_t num_l2_claims = 0, num_min_l1_claims = 0xffffffffu, min_l1_domain_idx = 0, num_own_l1_claims = 0;
                    // Update the max L2 claims, the min L1 claims with its domain, and this domain's L1 claims
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumLocalityDomains; ++ i) {
                        const uint32_t num_l1_claims = ptx::ld_relaxed_gpu(workspace.get_l1_task_count_ptr() + i);
                        num_l2_claims = cute::max(num_l2_claims, ptx::ld_relaxed_gpu(workspace.get_l2_task_count_ptr() + i));
                        num_own_l1_claims = i == sm_locality_domain_idx ? num_l1_claims : num_own_l1_claims;
                        min_l1_domain_idx = num_l1_claims < num_min_l1_claims ? i : min_l1_domain_idx;
                        num_min_l1_claims = cute::min(num_min_l1_claims, num_l1_claims);
                    }
                    const uint32_t last_l2_m_block = cute::min((num_l2_claims + kNumSMs / 2) / kNumLocalL2Clusters, num_total_m_blocks - 1);
                    const uint32_t num_required_l1_claims = (last_l2_m_block + 1) * kNumLocalL1Clusters;
                    decision = (num_min_l1_claims < num_required_l1_claims ? 1u << 31 : 0u) |
                               (num_own_l1_claims < num_required_l1_claims ? sm_locality_domain_idx : min_l1_domain_idx);
                }
                decision = ptx::exchange(decision, 0);
                want_l1 = decision >> 31;
                l1_domain_idx = decision & ~(1u << 31);
            }
            if (want_l1) {
                // One local L1 task per scheduler; globally this is one CTA-pair wave.
                if (not use_l1_lead)
                    -- num_sched_l1_waves;

                // No more L1 tasks
                if (not (use_l1_lead ?
                         get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), l1_domain_idx, num_total_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx) :
                         get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), num_total_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))) {
                    // The L1 lead re-reads the counters: a drained domain covers every L2 M block
                    if (not use_l1_lead)
                        num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }

                // Create task
                return create_task<kNumL1Clusters>(BlockPhase::Linear1, m_block_idx, local_n_cluster_idx, domain_idx, L1_SHAPE_N, L1_SHAPE_K);
            } else {
                if (not get_next_task_idx<kNumL2Clusters>(workspace.get_l2_task_count_ptr(), num_total_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))
                    break;

                if (not use_l1_lead and num_sched_l1_waves != kNumSchedL1WavesDone)
                    num_sched_l1_waves = 1;

                // Create task
                uint32_t chunk_end_block = 0;
                auto task_info = create_task<kNumL2Clusters>(
                    BlockPhase::Linear2, m_block_idx, local_n_cluster_idx, domain_idx, L2_SHAPE_N, L2_SHAPE_K, &chunk_end_block);

                // Wait until all required L1 tasks are fetched from all scheduling queues
                const auto num_required_l1_tasks = chunk_end_block * (kNumL1Clusters / kNumLocalityDomains);
                #pragma unroll
                for (uint32_t i = 0; i < kNumLocalityDomains; ++ i) {
                    const auto counts = workspace.get_l1_task_count_ptr();
                    if constexpr (kPairTasks) {
                        while (__any_sync(0xffffffff, ptx::ld_volatile(counts + i) < num_required_l1_tasks)) {
                            if (not get_next_task_idx<kNumL1Clusters>(counts, i, num_total_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))
                                break;
                            publish_task(create_task<kNumL1Clusters>(BlockPhase::Linear1, m_block_idx, local_n_cluster_idx,
                                                                    domain_idx, L1_SHAPE_N, L1_SHAPE_K), ptx::get_lane_idx());
                            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
                        }
                    } else {
                        while (ptx::ld_volatile(counts + i) < num_required_l1_tasks) {}
                    }
                }
                return task_info;
            }
        }
        return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
    }

    CUTLASS_DEVICE void publish_task(const task_info_t& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            task_info_full_barriers[sched_stage_idx].arrive_and_expect_tx(sizeof(task_info_t), lane_idx);
            ptx::st_async_cluster(
                task_infos + sched_stage_idx, task_info,
                lane_idx, task_info_full_barriers[sched_stage_idx]
            );
        }
        __syncwarp();
        advance_sched_pipeline();
    }

    template <BlockPhase kBlockPhase, uint32_t kShapeN, uint32_t kShapeK>
    CUTLASS_DEVICE void shared_mainloop(const uint32_t& num_tokens, const uint32_t& lane_idx, const uint32_t* task_count_ptr) {
        constexpr uint32_t kNumNClusters = kShapeN / BLOCK_N / 2;
        constexpr uint32_t kNumLocalNClusters = kNumNClusters / kNumLocalityDomains;
        DG_STATIC_ASSERT(kNumNClusters % kNumLocalityDomains == 0, "Each domain must take whole clusters");
        const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
        uint32_t m_block_idx, local_n_cluster_idx, domain_idx;
        while (true) {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);

            // Use dynamic scheduling to reduce tailing across shared L1/L2 tile shapes.
            if (not get_next_task_idx<kNumNClusters>(task_count_ptr, num_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))
                break;
            const uint32_t n_cluster_idx = domain_idx * kNumLocalNClusters + local_n_cluster_idx;
            const uint32_t valid_m = cute::min(num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
            publish_task(task_info_t(kBlockPhase, 0, m_block_idx, n_cluster_idx, m_block_idx, valid_m, kShapeN, kShapeK, num_m_blocks), lane_idx);
        }
    }

    CUTLASS_DEVICE void mainloop(const uint32_t& num_tokens, const uint8_t* sm_locality_domains) {
        const auto lane_idx = ptx::get_lane_idx();
        sm_locality_domain_idx = kNumLocalityDomains == 1 ? 0u : sm_locality_domains[ptx::get_sm_idx()];

        // Shared L2 tasks go before the routed tasks if one wave fits the dispatch gap and `BLOCK_M < 192`.
        // With 192- and 240-row tiles they go at the tail, where they fill the CTA pairs that idle during the
        // last routed M blocks' L1 -> L2 chain instead of waiting for the shared L1 ahead of the routed L1 tasks.
        constexpr uint32_t kNumSharedL2Clusters = SHARED_L2_SHAPE_N / BLOCK_N / 2;
        constexpr bool kIsSharedL2EarlyTile = BLOCK_M < 192;
        const bool is_shared_l2_early = kIsSharedL2EarlyTile and
            math::ceil_div(num_tokens, BLOCK_M) * kNumSharedL2Clusters <= kNumSMs / 2;
        if constexpr (kHasShared) {
            // Shared expert L1 tasks do not depend on dispatch.
            shared_mainloop<BlockPhase::SharedLinear1, SHARED_L1_SHAPE_N, SHARED_L1_SHAPE_K>(
                num_tokens, lane_idx, workspace.get_shared_l1_task_count_ptr());
            if (is_shared_l2_early)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Wait dispatch's results
        fetch_expert_recv_count();
        init_l1_schedule();

        // Generate routed tasks. Keep the original wait -> claim -> publish ordering:
        // `get_next_task()` advances global task counters and must not run before the
        // schedule slot is released by consumers.
        task_info_t task_info;
        do {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            task_info = get_next_task();
            if (task_info.is_valid()) publish_task(task_info, lane_idx);
        } while (task_info.is_valid());

        if constexpr (kHasShared) {
            if (not is_shared_l2_early)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Sentinel.
        publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
        task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
    }
};

#endif

} // namespace deep_gemm::sched
