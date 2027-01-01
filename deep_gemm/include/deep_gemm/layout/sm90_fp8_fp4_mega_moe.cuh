#pragma once

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>

namespace deep_gemm::layout {

// SM90 (`impls/sm90_fp8_fp4_mega_moe.cuh`) only instantiates BLOCK_M in {64, 128}, so its pool/SF sizing uses this set
static constexpr int kNumSM90FP8FP4CandidateBlockMs = 2;
static constexpr int kSM90FP8FP4CandidateBlockM[kNumSM90FP8FP4CandidateBlockMs] = {64, 128};
static constexpr int kSM90FP8FP4MaxCandidateBlockM = 128;
static constexpr int kSM90FP8FP4LCMBlockM = 128;
static constexpr uint32_t kSM90FP8FP4LagUnitM = 8;

// Compact tile tags reserve the top three bits for the pair/split flag and phase.
static constexpr uint32_t kSM90FP8FP4TileTagBits = 29;

CUTLASS_HOST_DEVICE constexpr uint32_t get_sm90_fp8_fp4_tile_field_bits(uint32_t max_value) {
    uint32_t bits = 1;
    while (bits < 32 and (max_value >> bits) != 0)
        ++ bits;
    return bits;
}

CUTLASS_HOST_DEVICE constexpr uint32_t get_sm90_fp8_fp4_tile_tag_bits(
    const uint32_t num_experts_per_rank, const uint32_t num_max_pool_blocks,
    const uint32_t num_l1_block_ns, const uint32_t num_l2_block_ns) {
    return get_sm90_fp8_fp4_tile_field_bits(num_experts_per_rank) +
           get_sm90_fp8_fp4_tile_field_bits(num_max_pool_blocks) +
           get_sm90_fp8_fp4_tile_field_bits(num_l1_block_ns > num_l2_block_ns ? num_l1_block_ns : num_l2_block_ns);
}

// Split-K region (MXFP4 small-B, kernel kSplitKMaxTokens; notes §52), behind the combine buffer of every fused symm buffer: one u32
// ready flag per tile slot (zeroed by SM0 in the tail of every launch), then per tile slot the fp32 partial of the K half 1 CTA
// (256 math threads x 2 weight halves x 16 swap accumulators). L1 tiles take slots [0, P x L1 n-blocks), L2 tiles follow (P = the
// split-K pool blocks: at most kNumSMs / (2 x L1 n-blocks), so 128 slots hold Flash / Pro; ~4 MiB)
static constexpr uint32_t kSM90FP8FP4SplitKTileSlots = 128;
static constexpr uint32_t kSM90FP8FP4SplitKTileFloats = 256 * 32;
static constexpr uint64_t kSM90FP8FP4SplitKFlagBytes = kSM90FP8FP4SplitKTileSlots * sizeof(uint32_t);
static constexpr uint64_t kSM90FP8FP4SplitKBytes =
    kSM90FP8FP4SplitKFlagBytes + static_cast<uint64_t>(kSM90FP8FP4SplitKTileSlots) * kSM90FP8FP4SplitKTileFloats * sizeof(float);

CUTLASS_HOST_DEVICE constexpr uint32_t get_sm90_fp8_fp4_split_k_max_pool_blocks(
    const uint32_t num_experts_per_rank, const uint32_t num_sms,
    const uint32_t l1_n, const uint32_t l2_n, const uint32_t block_n) {
    return math::constexpr_min(math::constexpr_min(num_experts_per_rank, num_sms / (2 * (l1_n / block_n))),
                               math::constexpr_min(num_sms / (l2_n / block_n),
                                                   kSM90FP8FP4SplitKTileSlots / ((l1_n + l2_n) / block_n)));
}

// Combine staging ladder of `impls/sm90_fp8_fp4_mega_moe.cuh`, shared with the host so a hidden size the
// vectorization cannot serve is reported before JIT compilation. Three whole-row slots per combine
// warp; the row is combined in chunks when they do not fit the shared memory in front of the barriers.
static constexpr uint32_t kSM90FP8FP4CombineChunkSlots = 3;
static constexpr uint32_t kSM90FP8FP4CombineMaxRegistersPerLane = 128;
static constexpr uint32_t kSM90FP8FP4CombineElemBytes = 2;   // bf16

CUTLASS_HOST_DEVICE constexpr uint64_t get_sm90_fp8_fp4_moe_combine_worklist_bytes(
    const uint32_t num_max_tokens_per_rank, const uint32_t num_sms, const uint32_t num_combine_warps) {
    const auto stripes = math::constexpr_ceil_div(static_cast<uint64_t>(num_max_tokens_per_rank),
                                                static_cast<uint64_t>(num_sms) * num_combine_warps);
    return (1 + num_combine_warps * stripes) * sizeof(uint32_t);
}

CUTLASS_HOST_DEVICE constexpr uint32_t get_sm90_fp8_fp4_moe_combine_num_chunks(
    const uint32_t hidden, const uint32_t num_combine_warps,
    const uint32_t smem_before_barriers, const bool split_mn_warpgroups) {
    // hidden = 7 * 1024 is combined in 7 chunks, which keeps the 32-lane uint4 mapping
    if (split_mn_warpgroups)
        return hidden % 7 == 0 ? 7u : (hidden >= 1024 ? 4u : 1u);
    const uint64_t one_chunk_bytes = static_cast<uint64_t>(kSM90FP8FP4CombineChunkSlots) *
                                     num_combine_warps * hidden * kSM90FP8FP4CombineElemBytes;
    // 2 chunks do not always fit either: hidden 7168 at 3 stages needs 3 * 8 * 14336 / 2 = 172032 B of staging and
    // the region in front of the barriers is short of that, so the ladder goes on to 4
    const uint32_t num_chunks_if_chunked = one_chunk_bytes / 2 <= smem_before_barriers ? 2u : 4u;
    return (one_chunk_bytes <= smem_before_barriers and
            hidden <= 32u * kSM90FP8FP4CombineMaxRegistersPerLane) ? 1u : num_chunks_if_chunked;
}

CUTLASS_HOST_DEVICE constexpr bool is_sm90_fp8_fp4_moe_combine_vectorization_legal(
    const uint32_t hidden, const uint32_t num_combine_warps,
    const uint32_t smem_before_barriers, const bool split_mn_warpgroups) {
    const auto num_chunks = get_sm90_fp8_fp4_moe_combine_num_chunks(
        hidden, num_combine_warps, smem_before_barriers, split_mn_warpgroups);
    const uint64_t selected_chunk_bytes = static_cast<uint64_t>(kSM90FP8FP4CombineChunkSlots) *
        num_combine_warps * hidden * kSM90FP8FP4CombineElemBytes / num_chunks;
    // every lane moves whole 16-byte elements, so a chunk must be a whole number of 32-lane rounds
    return hidden > 0u and hidden % num_chunks == 0u and
           selected_chunk_bytes <= smem_before_barriers and
           (hidden * kSM90FP8FP4CombineElemBytes / num_chunks) % (32u * sizeof(uint4)) == 0u;
}

CUTLASS_HOST_DEVICE constexpr uint32_t get_sm90_mxfp4_combine_slice_bytes(
    const uint32_t hidden, const uint32_t num_topk,
    const uint32_t num_combine_warps, const uint32_t num_chunk_bytes) {
    const auto hidden_bytes = hidden * kSM90FP8FP4CombineElemBytes;
    return hidden_bytes % 1024u == 0 and num_topk * 1024u <= num_chunk_bytes and
           hidden_bytes / 1024u >= num_combine_warps ? 1024u : 512u;
}

template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_sm90_fp8_fp4_max_pool_tokens(T num_ranks, T num_max_tokens_per_rank, T num_topk,
                                                             T num_experts_per_rank) {
    const auto num_max_recv_tokens = num_ranks * num_max_tokens_per_rank;
    const auto num_max_experts_per_token = math::constexpr_min(num_topk, num_experts_per_rank);
    return math::constexpr_align(
        num_max_recv_tokens * num_max_experts_per_token + num_experts_per_rank * (static_cast<T>(kSM90FP8FP4MaxCandidateBlockM) - 1),
        static_cast<T>(kSM90FP8FP4LCMBlockM));
}

// SM90 tile table: at most ceil(total tiles / num_sms) entries per CTA plus the end marker, 16 bytes each (host smem sizing and the kernel layout both use this)
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_sm90_fp8_fp4_tile_table_entries(T num_max_pool_tokens, T block_m, T num_l1_block_ns,
                                                            T num_l2_block_ns, T num_sms) {
    return math::constexpr_ceil_div((num_max_pool_tokens / block_m) * (num_l1_block_ns + num_l2_block_ns), num_sms) + 1;
}

// Compact table (8-byte entries): one spare entry more than the round-robin share, so the CTAs together absorb the whole bounded dynamic tail
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_sm90_fp8_fp4_tile_table_entries_compact(T num_max_pool_tokens, T block_m, T num_l1_block_ns,
                                                                    T num_l2_block_ns, T num_sms) {
    return get_sm90_fp8_fp4_tile_table_entries(num_max_pool_tokens, block_m, num_l1_block_ns, num_l2_block_ns, num_sms) + 1;
}

// SM90 MegaMoE predates the reusable ring workspace used by the SM100 kernels.
// Keep its compact layout explicit so Hopper codegen and buffer slicing stay
// identical to the tuned SM90 implementation while SM100 can use Workspace.
// The words remote ranks write into this workspace are double-buffered by launch parity (`t2_bank`); the per-expert recv counts are plain stores + one release flag per source rank, summed by the receivers.
struct SM90FP8FP4Workspace {
    static constexpr bool kHeadLL = true;
    void* base;
    uint32_t num_ranks, num_experts;
    // Sending indexes global expert IDs. Receiving indexes native experts followed by borrowed slots.
    uint32_t num_native_experts, num_experts_per_rank, num_recv_counts;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_max_recv_tokens_per_expert;

    uint32_t num_max_pool_tokens;
    uint32_t num_max_pool_blocks;

    // Ring-buffer capacity (defaults to the full pool): only the reusable
    // full/empty semaphores are sized by it, sized conservatively at
    // `kMinCandidateBlockM` granularity so any compiled BLOCK_M fits.
    uint32_t num_ring_tokens;
    uint32_t num_ring_blocks;

    // bank of the words remote ranks write into THIS rank's workspace (recv counts, done flags, L2 tile counts): launch g
    // uses bank g & 1 and zeroes bank (g + 1) & 1 after its tag-1 barrier, so nothing of generation g is zeroed while a remote rank may still write it
    uint32_t t2_bank = 0;
#ifdef DG_SM90_DYNAMIC_MIGRATION
    uint32_t* shared_native_src_ptr = nullptr;
#endif

    static constexpr uint64_t kNumBarrierSignalBytes = 32;

    CUTLASS_HOST_DEVICE
    SM90FP8FP4Workspace(void* base,
                  const uint32_t& num_ranks,
                  const uint32_t& num_experts,
                  const uint32_t& num_max_tokens_per_rank,
                  const uint32_t& num_topk,
                  const uint32_t& num_ring_tokens = 0,
                  const uint32_t& num_borrowed_slots = 0):
        base(base),
        num_ranks(num_ranks), num_experts(num_experts),
        num_max_tokens_per_rank(num_max_tokens_per_rank),
        num_ring_tokens(num_ring_tokens) {
        num_native_experts = num_experts / num_ranks;
        num_experts_per_rank = num_native_experts + num_borrowed_slots;
        num_recv_counts = num_experts + num_ranks * num_borrowed_slots;
        num_max_recv_tokens_per_expert = num_ranks * num_max_tokens_per_rank;
        num_max_pool_tokens = get_sm90_fp8_fp4_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
        num_max_pool_blocks = num_max_pool_tokens / kMinCandidateBlockM;
        num_ring_blocks = (num_ring_tokens == 0 ? num_max_pool_tokens : num_ring_tokens) / kMinCandidateBlockM;
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_num_bytes() const {
        uint64_t num_bytes = 0;
        num_bytes += kNumBarrierSignalBytes;
        num_bytes += (num_experts + num_recv_counts) * sizeof(uint64_t);
        num_bytes += num_experts_per_rank * sizeof(uint64_t);
        num_bytes += math::align(num_max_pool_blocks, 2u) * sizeof(uint32_t);
        num_bytes += num_max_pool_blocks * sizeof(uint64_t);
        // Ring full/empty semaphores (alias the arrival arrays for `*_full`)
        num_bytes += num_ring_blocks * sizeof(uint32_t) * 2;
        num_bytes += num_experts_per_rank * num_ranks * num_max_recv_tokens_per_expert * sizeof(int);
#ifdef DG_SM90_DYNAMIC_MIGRATION
        if (shared_native_src_ptr)
            num_bytes -= uint64_t(num_native_experts) * num_ranks * num_max_recv_tokens_per_expert * sizeof(int);
#endif
        num_bytes += num_max_pool_tokens * sizeof(TokenSrcMetadata);
        // early-combine flags, tile counts and the launch-parity second bank; padded to 1 KiB so the data pools that follow keep their alignment
        num_bytes += math::align<uint64_t>(get_t2_bank1_bytes() + get_t2_bank1_offset_in_flags(), 1024);
        // Borrowed slots change the metadata length. Keep the following
        // activation pools on a KiB boundary across migration slot counts.
        if (num_experts_per_rank != num_native_experts)
            return math::align<uint64_t>(num_bytes, 1024);
        return math::align<uint64_t>(num_bytes, 16);
    }

    // Bank geometry (bank 1 = the copy behind bank 0, 8-byte aligned): u64 part [recv_count x num_recv_counts | unused x num_experts_per_rank],
    // u32 part [done_flag x num_experts | l2_tile_done_count x num_experts_per_rank | head count flags x num_ranks]
    CUTLASS_HOST_DEVICE
    uint32_t get_t2_bank_flag_words() const {
        return num_experts + num_experts_per_rank + num_ranks;
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_t2_bank1_offset_in_flags() const {
        return math::align<uint64_t>(get_t2_bank_flag_words() * sizeof(uint32_t), 8);
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_t2_bank1_bytes() const {
        return (num_recv_counts + num_experts_per_rank) * sizeof(uint64_t) + get_t2_bank_flag_words() * sizeof(uint32_t);
    }

    CUTLASS_HOST_DEVICE
    void* get_end_ptr() const {
        return math::advance_ptr(base, get_num_bytes());
    }

    static constexpr uint32_t kNumMaxGridSyncCounters = 4;

    template <uint32_t kIndex = 0>
    CUTLASS_DEVICE
    uint32_t* get_grid_sync_count_ptr() const {
        DG_STATIC_ASSERT(kIndex < kNumMaxGridSyncCounters, "Grid sync index out of bounds");
        return static_cast<uint32_t*>(base) + kIndex;
    }

    CUTLASS_DEVICE
    uint32_t* get_nvl_barrier_counter_ptr() const {
        return static_cast<uint32_t*>(base) + kNumMaxGridSyncCounters;
    }

    CUTLASS_DEVICE
    int* get_nvl_barrier_signal_ptr(const uint32_t& phase) const {
        return math::advance_ptr<int>(
            base, (kNumMaxGridSyncCounters + 1) * sizeof(uint32_t) + phase * sizeof(int));
    }

    // Launch parity word (last word of the 32-byte signal block; flipped by SM0 in the tail of every launch, read after the PDL wait)
    CUTLASS_DEVICE
    uint32_t* get_t2_parity_ptr() const {
        return static_cast<uint32_t*>(base) + kNumMaxGridSyncCounters + 3;
    }

    CUTLASS_DEVICE
    uint64_t* get_expert_send_count_ptr(const uint32_t& expert_idx = 0) const {
        return math::advance_ptr<uint64_t>(base, kNumBarrierSignalBytes) + expert_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_bank0_u64_end_ptr() const {
        return get_expert_send_count_ptr(num_experts + num_recv_counts) + num_experts_per_rank;
    }

    CUTLASS_DEVICE
    uint64_t* get_t2_recv_count_bank_ptr(const uint32_t& bank) const {
        return bank ? get_t2_bank1_recv_count_ptr() : get_expert_send_count_ptr(num_experts);
    }

    CUTLASS_DEVICE
    uint64_t* get_expert_recv_count_ptr(
        const uint32_t& rank_idx = 0, const uint32_t& expert_idx = 0) const {
        return get_t2_recv_count_bank_ptr(t2_bank) + rank_idx * num_experts_per_rank + expert_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_l1_arrival_count_ptr(const uint32_t& pool_block_idx = 0) const {
        return reinterpret_cast<uint32_t*>(get_bank0_u64_end_ptr()) + pool_block_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_l2_arrival_mask_ptr(const uint32_t& pool_block_idx = 0) const {
        const auto base = get_l1_arrival_count_ptr(math::align(num_max_pool_blocks, 2u));
        return reinterpret_cast<uint64_t*>(base) + pool_block_idx;
    }

    // Ring-mode counting semaphores. `*_full` alias the legacy arrival arrays
    // (u32 view for L2), `*_empty` live in the dedicated ring area.
    CUTLASS_DEVICE
    uint32_t* get_l1_full_count_ptr(const uint32_t& ring_block_idx = 0) const {
        return get_l1_arrival_count_ptr(ring_block_idx);
    }

    CUTLASS_DEVICE
    uint32_t* get_l2_full_count_ptr(const uint32_t& ring_block_idx = 0) const {
        return reinterpret_cast<uint32_t*>(get_l2_arrival_mask_ptr(ring_block_idx));
    }

    CUTLASS_DEVICE
    uint32_t* get_l1_empty_count_ptr(const uint32_t& ring_block_idx = 0) const {
        const auto base = reinterpret_cast<uint32_t*>(
            get_l2_arrival_mask_ptr(num_max_pool_blocks));
        return base + ring_block_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_l2_empty_count_ptr(const uint32_t& ring_block_idx = 0) const {
        return get_l1_empty_count_ptr(num_ring_blocks) + ring_block_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_src_token_topk_idx_ptr(
        const uint32_t& expert_idx = 0, const uint32_t& rank_idx = 0, const uint32_t& token_idx = 0) const {
        const auto base = get_l2_empty_count_ptr(num_ring_blocks);
#ifdef DG_SM90_DYNAMIC_MIGRATION
        if (shared_native_src_ptr) {
            const auto stride = uint64_t(num_ranks) * num_max_recv_tokens_per_expert;
            auto* row = expert_idx < num_native_experts
                ? shared_native_src_ptr + expert_idx * stride
                : base + (expert_idx - num_native_experts) * stride;
            return row + rank_idx * num_max_recv_tokens_per_expert + token_idx;
        }
#endif
        return reinterpret_cast<uint32_t*>(base) +
            expert_idx * (num_ranks * num_max_recv_tokens_per_expert) +
            rank_idx * num_max_recv_tokens_per_expert + token_idx;
    }

    CUTLASS_DEVICE
    TokenSrcMetadata* get_token_src_metadata_ptr(const uint32_t& pool_token_idx = 0) const {
#ifdef DG_SM90_DYNAMIC_MIGRATION
        if (shared_native_src_ptr) {
            auto* borrowed_src = get_l2_empty_count_ptr(num_ring_blocks);
            const auto rows = uint64_t(num_experts_per_rank - num_native_experts);
            return reinterpret_cast<TokenSrcMetadata*>(
                borrowed_src + rows * num_ranks * num_max_recv_tokens_per_expert) + pool_token_idx;
        }
#endif
        const auto base = reinterpret_cast<TokenSrcMetadata*>(get_src_token_topk_idx_ptr(num_experts_per_rank));
        return base + pool_token_idx;
    }

    // early-combine done flags: set by the owning rank once all L2 tiles of a global expert have scattered. Warps 1.. combine
    // a token as soon as its top-k experts' flags are all set, overlapping that with the same all-rank barrier the other
    // mode also takes; tokens whose flags are not all set are combined after it
    CUTLASS_DEVICE
    uint32_t* get_expert_done_flag_ptr_bank0(const uint32_t& expert_idx = 0) const {
        return reinterpret_cast<uint32_t*>(get_token_src_metadata_ptr(num_max_pool_tokens)) + expert_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_t2_bank1_recv_count_ptr() const {
        return reinterpret_cast<uint64_t*>(
            reinterpret_cast<uint8_t*>(get_expert_done_flag_ptr_bank0()) + get_t2_bank1_offset_in_flags());
    }

    CUTLASS_DEVICE
    uint32_t* get_t2_flag_bank_ptr(const uint32_t& bank) const {
        return bank ? reinterpret_cast<uint32_t*>(get_t2_bank1_recv_count_ptr() + num_recv_counts + num_experts_per_rank)
                    : get_expert_done_flag_ptr_bank0();
    }

    CUTLASS_DEVICE
    uint32_t* get_expert_done_flag_ptr(const uint32_t& expert_idx = 0) const {
        return get_t2_flag_bank_ptr(t2_bank) + expert_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_l2_tile_done_count_ptr(const uint32_t& local_expert_idx = 0) const {
        return get_t2_flag_bank_ptr(t2_bank) + num_experts + local_expert_idx;
    }

    // per source rank "my recv counts for you are stored" flag (st.release.sys by the source's SM0 after its count stores; receivers poll)
    CUTLASS_DEVICE
    uint32_t* get_hll_count_flag_ptr(const uint32_t& src_rank_idx = 0) const {
        return get_t2_flag_bank_ptr(t2_bank) + num_experts + num_experts_per_rank + src_rank_idx;
    }
};

// Offsets from ONE symmetric base. The native prefix stays ABI-identical, including
// the split-K flags which must remain zero between launches. Only the partials
// behind them are write-before-read scratch. All quantities below are bytes.
struct SM90FP8FP4SharedMigrationLayout {
    uint64_t native_workspace_end, native_src_offset, native_splitk_flags_offset, native_total_bytes;
    uint64_t combine_token, l1_token, l2_token, input_token, l1_sf, l2_sf, input_sf;
    uint64_t input_topk_idx, input_topk_weights, l1_topk_weights;
    uint64_t tail_workspace_offset, total_bytes;

    CUTLASS_HOST_DEVICE
    static uint64_t padded_sf_tokens(uint64_t tokens) {
        // BM64 needs twice as many padded rows as BM128. Avoid referencing
        // the host candidate array in device code.
        return get_num_sf_ring_tokens(tokens, uint64_t(64));
    }

    CUTLASS_HOST_DEVICE
    uint64_t place(uint64_t& cursor, uint64_t bytes) const {
        auto start = math::align<uint64_t>(cursor, 1024);
        const auto end = native_splitk_flags_offset + kSM90FP8FP4SplitKFlagBytes;
        if (start < end && start + bytes > native_splitk_flags_offset)
            start = math::align<uint64_t>(end, 1024);
        cursor = start + bytes;
        return start;
    }

    CUTLASS_HOST_DEVICE
    SM90FP8FP4SharedMigrationLayout(uint32_t ranks, uint32_t experts, uint32_t capacity,
                                   uint32_t topk, uint32_t hidden, uint32_t intermediate,
                                   uint32_t native_ring, uint32_t mig_ring, uint32_t l2_gran,
                                   uint32_t borrowed) {
        const SM90FP8FP4Workspace native(nullptr, ranks, experts, capacity, topk, native_ring);
        const SM90FP8FP4Workspace mig(nullptr, ranks, experts, capacity, topk, mig_ring, borrowed);
        native_workspace_end = native.get_num_bytes();
        native_src_offset = native.kNumBarrierSignalBytes +
            (experts + native.num_recv_counts + native.num_native_experts) * sizeof(uint64_t) +
            math::align(native.num_max_pool_blocks, 2u) * sizeof(uint32_t) +
            native.num_max_pool_blocks * sizeof(uint64_t) + 2 * native.num_ring_blocks * sizeof(uint32_t);
        const uint64_t n = native_ring ? native_ring : native.num_max_pool_tokens;
        const uint64_t m = mig_ring ? mig_ring : mig.num_max_pool_tokens;
        const uint64_t cap = capacity, h = hidden, i = intermediate;
        const auto combine = cap * topk * h * 2;
        native_splitk_flags_offset = native_workspace_end + cap * (h + h / 32 + topk * 12) +
            n * (h + i + 4) + padded_sf_tokens(n) * (h / 32 + i * 4 / l2_gran) + combine;
        native_total_bytes = native_splitk_flags_offset + kSM90FP8FP4SplitKBytes;

        auto cursor = native_workspace_end;
        combine_token = place(cursor, combine);
        l1_token = place(cursor, m * h);
        l2_token = place(cursor, m * i);
        input_token = place(cursor, cap * h);
        l1_sf = place(cursor, padded_sf_tokens(m) * h / 32);
        l2_sf = place(cursor, padded_sf_tokens(m) * i * 4 / l2_gran);
        input_sf = place(cursor, cap * h / 32);
        input_topk_idx = place(cursor, cap * topk * 8);
        input_topk_weights = place(cursor, cap * topk * 4);
        l1_topk_weights = place(cursor, m * 4);
        tail_workspace_offset = math::align<uint64_t>(cursor > native_total_bytes ? cursor : native_total_bytes, 1024);
        // EP >= 2 and 128-aligned capacity make each removed row a multiple of 1 KiB.
        const auto shared_bytes = uint64_t(native.num_native_experts) * ranks * native.num_max_recv_tokens_per_expert * sizeof(uint32_t);
        total_bytes = tail_workspace_offset + mig.get_num_bytes() - shared_bytes;
    }
};

} // namespace deep_gemm::layout
