#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#define DG_HOST_ASSERT(cond) assert(cond)
#include <deep_gemm/scheduler/mega_moe/fixed_windows.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

using namespace deep_gemm::sched;

void check_prefixes() {
    for (uint32_t experts : {1u, 32u, 33u, 48u, 64u}) {
        for (uint32_t first = 0; first < experts; ++ first) {
            std::array<uint32_t, 64> rows{}, ends{};
            uint32_t prefix = 0;
            for (uint32_t index = 0; index < ends.size(); ++ index) {
                if (index >= first and index < experts)
                    rows[index] = (index - first + 1) % 7;
                prefix += packed_extent(rows[index]);
                ends[index] = prefix;
            }
            uint32_t linear = 0, pool = 0;
            for (uint32_t index = 0; index < experts; ++ index) {
                for (uint32_t row = 0; row < rows[index]; row += 2, ++ linear) {
                    const auto part = linear >= (ends[31] & 0xffffu) ? 32u : 0u;
                    uint32_t owner = part;
                    while (owner < part + 32 and linear >= (ends[owner] & 0xffffu))
                        ++ owner;
                    assert(owner == index);
                    const auto start = ends[owner] - packed_extent(rows[owner]);
                    assert((start >> 16) == pool and (start & 0xffffu) == linear - row / 2);
                }
                pool += rows[index];
            }
            assert((prefix >> 16) == pool and (prefix & 0xffffu) == linear);
        }
    }
}

template <uint32_t LocalN>
void check_stripes() {
    constexpr uint32_t base = 31, pool = 79;
    for (uint32_t rows = 1; rows <= 64; ++ rows) {
        std::array<bool, 64 * LocalN> seen{};
        const auto claims = vertical_claims(rows);
        for (uint32_t claim = 0; claim < claims; ++ claim) {
            for (uint32_t column = 0; column < LocalN; ++ column) {
                const auto tile = paired_tile<LocalN>((pool << 16) | base, rows, base + claim, column, 1);
                assert(tile.row < rows and tile.pool == pool + tile.row);
                assert(tile.column / LocalN == 1);
                assert(tile.claim_end > base + claim and tile.claim_end <= base + claims);
                assert(tile.claim_end > base + tile.row / 2);
                if ((claim | 1u) < claims) {
                    const auto peer = paired_tile<LocalN>((pool << 16) | base, rows, base + claim, column ^ 1u, 1);
                    assert(tile.column == peer.column and tile.claim_end == peer.claim_end);
                    assert((tile.row / 2 ^ 1u) == peer.row / 2);
                }
                for (auto row = tile.row & ~1u; row <= tile.row; ++ row) {
                    auto& visited = seen[row * LocalN + tile.column % LocalN];
                    assert(not visited);
                    visited = true;
                }
            }
        }
        for (uint32_t index = 0; index < rows * LocalN; ++ index)
            assert(seen[index]);
        assert(packed_extent(rows) == (rows << 16) + claims);
    }
}

void check_dependencies() {
    for (uint32_t rows = 1; rows <= 64; ++ rows) {
        std::array<uint32_t, 64> last_l1{};
        const auto claims = vertical_claims(rows);
        for (uint32_t ticket = 0; ticket < claims * 20; ++ ticket) {
            const auto tile = paired_tile<20>(0, rows, ticket / 20, ticket % 20, 0);
            for (auto row = tile.row & ~1u; row <= tile.row; ++ row)
                last_l1[row] = ticket + 1;
        }
        for (uint32_t ticket = 0; ticket < claims * 14; ++ ticket) {
            const auto tile = paired_tile<14>(0, rows, ticket / 14, ticket % 14, 0);
            for (auto row = tile.row & ~1u; row <= tile.row; ++ row)
                assert(last_l1[row] and last_l1[row] <= tile.claim_end * 20);
        }
    }
}

template <uint32_t BlockM>
void check_vertical() {
    for (uint32_t tokens = 0; tokens <= 16 * BlockM; ++ tokens) {
        const auto rows = (tokens + BlockM - 1) / BlockM;
        assert(vertical_claims(rows) == (rows + 1) / 2);
        for (const auto layer : {BlockPhase::Linear1, BlockPhase::Linear2}) {
            const bool linear1 = layer == BlockPhase::Linear1;
            uint32_t consumed = 0;
            for (uint32_t claim = 0; claim < vertical_claims(rows); ++ claim) {
                const auto row = vertical_row(claim, rows);
                assert(row < rows);
                const auto valid = row + 1 == rows ? tokens - row * BlockM : BlockM;
                const TaskInfo<false> task(layer, 2, row, 13, 7 + row, valid,
                                           linear1 ? 10240 : 7168, linear1 ? 7168 : 5120, rows);
                assert(task.shares_weight() == (consumed + 1 < rows));
                if (task.shares_weight()) {
                    const auto first = task.first_in_pair(BlockM);
                    assert(first.m_block_idx == consumed and first.pool_block_idx == 7 + consumed);
                    assert(first.valid_m == BlockM and first.n_cluster_idx == task.n_cluster_idx);
                    assert(first.block_phase == layer and first.local_expert_idx == task.local_expert_idx);
                    ++ consumed;
                }
                assert(task.m_block_idx == consumed and task.pool_block_idx == 7 + consumed);
                assert(task.valid_m == valid);
                ++ consumed;
            }
            assert(consumed == rows);
        }
    }
}

using WindowEnds = std::array<uint32_t, 9>;

template <uint32_t Depth>
void check_windows(WindowEnds linear1_ends, WindowEnds linear2_ends) {
    constexpr auto weights = FixedWindows<Depth>::kWeightStages;
    constexpr bool split = weights != Depth;
    for (uint32_t seed = 0; seed < (split ? weights * Depth : Depth); ++ seed) {
        for (uint32_t sequence = 0; sequence < 4096; ++ sequence) {
            FixedWindows<Depth> windows;
            std::array<uint32_t, Depth> generations{};
            std::array<uint32_t, weights> resident{}, last_read{};
            uint32_t base = seed + Depth * (sequence & 1u);
            uint32_t position = base;
            for (uint32_t prefix = 0; prefix < base; ++ prefix) {
                ++ generations[prefix % Depth];
                windows.advance();
            }
            for (uint32_t step = 0; step < 6; ++ step) {
                const bool paired = (sequence >> (2 * step)) & 1u;
                const bool linear1 = (sequence >> (2 * step + 1)) & 1u;
                const auto blocks = linear1 ? 28u : 20u;
                const auto& ends = linear1 ? linear1_ends : linear2_ends;
                uint32_t progress[2] = {}, completed[2] = {}, window = 0;
                bool expect_replay = false;
                windows.visit(linear1, paired, [&](uint32_t begin, uint32_t end, bool replay, bool final_window) {
                    assert(replay == expect_replay and begin == progress[replay]);
                    assert(begin < end and end <= blocks and final_window == (end == blocks));
                    assert(begin % 3 == 0 and (final_window or end % 3 == 0));
                    assert(paired ? end - begin <= weights and end == ends.at(window) : end == blocks);
                    uint32_t next_block = begin, waited = Depth;
                    windows.load(begin, end, [&](uint32_t block) {
                        const auto slot = (split ? position : base + block) % Depth;
                        assert(block == next_block and waited == slot);
                        ++ next_block;
                        waited = Depth;
                        assert(windows.slot == slot and windows.phase == (generations[slot] & 1u));
                        const auto weight = split ? windows.weight : slot;
                        assert(weight == (base + block) % weights);
                        assert(resident[weight] == (replay ? block + 1 : 0));
                        if (split and not replay and last_read[weight])
                            assert(position + 1 - last_read[weight] >= Depth);
                        last_read[weight] = ++ position;
                        resident[weight] = paired and not replay ? block + 1 : 0;
                        ++ generations[slot];
                    }, [&](uint32_t slot, uint32_t phase) {
                        assert(waited == Depth and slot < Depth);
                        assert(phase == ((generations.at(slot) & 1u) ^ 1u));
                        waited = slot;
                    });
                    assert(next_block == end and waited == Depth);
                    progress[replay] = end;
                    completed[replay] += final_window;
                    expect_replay = paired and not replay;
                    window += replay;
                });
                assert(not expect_replay and completed[0] == 1 and completed[1] == uint32_t(paired));
                assert(not paired or window == ends.size() or ends[window] == 0);
                assert(progress[0] == blocks and progress[1] == (paired ? blocks : 0));
                for (const auto pending : resident)
                    assert(pending == 0);
                base += blocks;
                const auto slot = (split ? position : base) % Depth;
                assert(windows.slot == slot and windows.phase == (generations[slot] & 1u));
            }
        }
    }
}

void check_expert_tiles() {
    static_assert(expert_extent<128, 64>(320) == (5u << 16) + 2u);
    static_assert(expert_extent<128, 64>(384) == (6u << 16) + 2u);
    uint32_t prefix = 0;
    for (uint32_t tokens = 0; tokens <= 1024; ++ tokens) {
        const auto rows = (tokens + 127u) / 128u;
        const auto extent = expert_extent<128, 64>(tokens);
        assert((extent & 0xffffu) == (tokens + 255u) / 256u);
        assert((extent >> 16) == (tokens + 63u) / 64u);
        std::array<bool, 8 * 20> seen{};
        for (uint32_t claim = 0; claim < vertical_claims(rows); ++ claim) {
            for (uint32_t column = 0; column < 20; ++ column) {
                const auto tile = paired_tile<20, 2>(prefix, rows, (prefix & 0xffffu) + claim, column, 0);
                const auto valid = std::min(tokens - tile.row * 128u, 128u);
                const TaskInfo<false> last(BlockPhase::Linear1, 0, tile.row, tile.column, tile.pool, valid, 10240, 7168, rows);
                for (uint32_t pass = 0; pass <= uint32_t(last.shares_weight()); ++ pass) {
                    const auto task = pass ? last.first_in_pair(128, 2) : last;
                    assert(task.pool_block_idx == (prefix >> 16) + 2u * task.m_block_idx);
                    const auto end = task.pool_block_idx + (task.valid_m + 63u) / 64u;
                    assert(end <= ((prefix + extent) >> 16));
                    auto& visited = seen.at(task.m_block_idx * 20 + task.n_cluster_idx);
                    assert(not visited);
                    visited = true;
                }
            }
        }
        for (uint32_t index = 0; index < rows * 20; ++ index)
            assert(seen[index]);
        prefix += extent;
    }
}

void check_combine_rows() {
    using deep_gemm::layout::Workspace;
    alignas(128) static std::array<uint8_t, sizeof(deep_gemm::layout::MegaMoESignals) + 1024 * 1024> storage{};
    for (const auto experts : {1u, 3u, 8u, 33u, 64u}) {
        for (const auto capacity : {1u, 63u, 64u, 511u, 512u}) {
            const Workspace workspace(storage.data(), 1, experts, capacity, 4, 65536);
            assert(workspace.get_num_bytes() <= storage.size());
            const auto first = reinterpret_cast<uintptr_t>(workspace.get_token_src_metadata_ptr());
            const auto last = reinterpret_cast<uintptr_t>(workspace.get_post_norm_sum_sq_ptr());
            auto** rows = workspace.get_combine_row_table();
            assert(reinterpret_cast<uintptr_t>(rows) % alignof(float4*) == 0);
            assert(reinterpret_cast<uintptr_t>(rows) >= first);
            assert(reinterpret_cast<uintptr_t>(rows + workspace.num_max_pool_tokens) <= last);
            std::array<float4, 2> destinations{};
            rows[0] = destinations.data();
            rows[workspace.num_max_pool_tokens - 1] = destinations.data() + 1;
            assert(rows[0] == destinations.data());
            assert(rows[workspace.num_max_pool_tokens - 1] == destinations.data() + 1);
        }
    }
}

void check_expert_scales() {
    static_assert(ExpertScaleLayout::kRows == 128);
    for (const auto width : {7168u, 5120u}) {
        const auto words = width / 64u;
        const ExpertScaleLayout layout{words};
        for (const auto page : {0u, 1u, 31u, 4095u, 65531u}) {
            for (const auto rows : {64u, 128u, 256u}) {
                const auto limit = uint64_t(page + rows / 64u) * words * 128u;
                for (uint32_t word = 0; word < words; word += 4) {
                    for (uint32_t first = 0; first < rows; first += 128) {
                        const auto column = layout.column(page + first / 128u, word);
                        const uint64_t begin = uint64_t(column) * 128u;
                        assert(begin >= uint64_t(page) * words * 128u and begin + 512u <= limit);
                        std::array<bool, 512> seen{};
                        for (uint32_t row = 0; row < std::min(rows, 128u); ++ row) {
                            for (uint32_t chunk = 0; chunk < 4; ++ chunk) {
                                const auto index = layout.offset(page, first + row, word + chunk);
                                assert(index == begin + chunk * 128u + row % 32u * 4u + row / 32u);
                                assert(not seen.at(index - begin));
                                seen[index - begin] = true;
                            }
                        }
                    }
                }
            }
        }
    }
}

void check_wide_tiles() {
    static_assert(sizeof(TaskInfo<false, true>) == 32);
    static_assert(ExpertPlan{0}.rows() == 0 and ExpertPlan{0}.claims() == 0);
    static_assert(ExpertPlan{511}.rows() == 4 and ExpertPlan{511}.claims() == 2);
    static_assert(ExpertPlan{65}.leading_rows(1) == 64 and ExpertPlan{128}.leading_rows(0) == 0);
    static_assert(ExpertPlan{449}.leading_rows(1) == 256 and ExpertPlan{449}.leading_rows(3) == 64);
    static_assert(ExpertPlan{512}.rows() == 2 and ExpertPlan{512}.claims() == 1);
    static_assert(dense_expert_priority(0) == 0 and dense_expert_priority(1) == 1);
    static_assert(dense_expert_priority(4) == 1 and dense_expert_priority(5) == 5);
    static_assert(ExpertPlan{193}.row(0) == 0 and ExpertPlan{193}.row(1) == 2);
    static_assert(ExpertPlan{321}.leading_rows(2) == 64 and ExpertPlan{383}.leading_rows(2) == 64);
    static_assert(ExpertPlan{833}.row(0) == 1 and ExpertPlan{833}.row(1) == 2 and ExpertPlan{833}.row(2) == 4);
    static_assert(ExpertPlan{705}.offset(3) == 640 and ExpertPlan{705}.in_tile(704) == 0);
    constexpr uint32_t base = 2 * kExpertStripe, pool = 79, start = (pool << 16) | base;
    for (uint32_t tokens = 0; tokens <= 4096; ++ tokens) {
        const ExpertPlan plan{tokens};
        std::array<uint32_t, 20> offsets{}, sizes{}, last_l1{}, leading{};
        uint32_t rows = 0, claims = 0;
        for (uint32_t offset = 0; offset < tokens; ++ rows) {
            const auto remaining = tokens - offset;
            const auto valid = remaining >= 256 ? 256u : remaining >= 128 ? 128u : std::min(remaining, 64u);
            offsets.at(rows) = offset;
            sizes.at(rows) = valid;
            assert(plan.offset(rows) == offset);
            for (uint32_t within = 0; within < valid; ++ within)
                assert(plan.in_tile(offset + within) == within);
            offset += valid;
        }
        for (uint32_t row = 0; row < rows; ++ row) {
            ++ claims;
            if (row + 3u == rows and sizes[row + 1u] == 64 and sizes[row + 2u] < 64)
                continue;
            if (row + 1 < rows) {
                leading[row + 1] = sizes[row];
                ++ row;
            }
        }
        assert(plan.rows() == rows and plan.claims() == claims and plan.offset(rows) == tokens);
        assert(dense_expert_priority(rows) == (claims > 2u ? rows : uint32_t(tokens != 0)));
        const auto extent = expert_extent<256, 64>(tokens);
        assert((extent >> 16) == (tokens + 63u) / 64u and (extent & 0xffffu) == claims);
        for (const auto layer : {BlockPhase::Linear1, BlockPhase::Linear2}) {
            const bool linear1 = layer == BlockPhase::Linear1;
            const auto columns = linear1 ? 20u : 14u;
            std::array<bool, 20 * 20> seen{};
            for (uint32_t ticket = 0; ticket < claims * columns; ++ ticket) {
                const auto linear = base + ticket / columns;
                const auto column = ticket % columns;
                const auto claim = linear1 ? expert_claim<20>(linear, column, 1, base + claims) :
                                             expert_claim<14>(linear, column, 1, base + claims);
                const auto tile = expert_tile(start, plan, claim);
                assert(tile.row < rows and tile.column / columns == 1);
                assert(tile.claim_end > linear and tile.claim_end <= base + claims);
                const auto valid = plan.offset(tile.row + 1u) - plan.offset(tile.row);
                const TaskInfo<false, true> last(layer, 2, tile.row, tile.column, tile.pool, valid,
                                                 linear1 ? 10240 : 7168, linear1 ? 7168 : 5120, rows,
                                                 plan.leading_rows(tile.row));
                const bool paired = leading[tile.row] != 0;
                assert(last.use_extra_act_slot() == (paired and leading[tile.row] == 256u and valid <= 64u));
                assert(last.expert_id() == 2 and last.leading_m() == leading[tile.row]);
                assert(last.shares_weight() == paired);
                const auto first = last.first_in_pair(256);
                assert(first.expert_id() == 2 and first.leading_m() == 0);
                assert(first.m_block_idx == tile.row - uint32_t(paired) and not first.shares_weight());
                for (uint32_t pass = 0; pass <= uint32_t(paired); ++ pass) {
                    const auto& task = pass ? last : first;
                    const auto row = task.m_block_idx;
                    assert(task.valid_m == sizes[row]);
                    const auto width = task.get_umma_aligned_valid_m();
                    assert(width <= 128u or (width == 256u and task.valid_m == 256u));
                    assert(task.pool_block_idx == pool + offsets[row] / 64u);
                    assert(task.n_cluster_idx == tile.column and task.num_m_blocks == rows);
                    auto& visited = seen.at(row * columns + tile.column % columns);
                    assert(not visited);
                    visited = true;
                    if (linear1)
                        last_l1[row] = ticket + 1;
                    else
                        assert(last_l1[row] and last_l1[row] <= (tile.claim_end - base) * 20);
                }
            }
            for (uint32_t index = 0; index < rows * columns; ++ index)
                assert(seen[index]);
        }
    }
}

uint32_t rotated_claim(const ExpertStripeRotation& rotation, uint32_t claim) {
    const auto stripe = ExpertStripeRotation::stripe_for(claim);
    const auto distance = rotation.distance(stripe & 31u);
    return ExpertStripeRotation::remap(claim, stripe < 32u ? distance : 0u);
}

void check_stripe_rotations() {
    static_assert(ExpertStripeRotation::stripe_bit(32) == 0);
    for (uint32_t end = 1; end <= 32; ++ end) {
        for (uint32_t claims = 1; claims <= end; ++ claims) {
            ExpertStripeRotation rotation;
            rotation.record(end, claims);
            assert(rotation.extend_first == (end == 15 and claims >= 3));
        }
    }
    for (uint32_t stripe = 1; stripe <= 33; ++ stripe) {
        const auto boundary = stripe * kExpertStripe;
        for (uint32_t length = 2; length <= 5; ++ length) {
            ExpertStripeRotation rotation;
            rotation.record(boundary - 1 + length, length);
            assert(rotation.distance(stripe) == 0);
            rotation.record(boundary + length, 1);
            rotation.record(boundary + length + 1, 1);
            const auto distance = stripe < 32 and length <= 4 ? length : 0u;
            assert(rotation.distance(stripe) == distance);
            for (uint32_t claim = boundary - 3; claim < boundary + 6; ++ claim) {
                auto expected = claim;
                if (claim == boundary - 1)
                    expected += distance;
                if (claim >= boundary and claim < boundary + distance)
                    -- expected;
                assert(rotated_claim(rotation, claim) == expected);
            }
        }
        ExpertStripeRotation blocked;
        blocked.record(boundary + 1, 2);
        blocked.record(boundary + 3, 2);
        assert(blocked.distance(stripe) == 0);
        blocked.record(boundary + 4, 1);
        assert(blocked.distance(stripe) == (stripe < 32 ? 4u : 0u));
        ExpertStripeRotation aligned;
        aligned.record(boundary + 1, 3);
        aligned.record(boundary + 2, 1);
        assert(aligned.distance(stripe) == 0);
    }
}

template <uint32_t Columns>
void check_extended_columns() {
    for (uint32_t claims = 15; claims <= 42; ++ claims) {
        std::array<uint32_t, 42> next{};
        for (uint32_t index = 0; index < claims * Columns; ++ index) {
            const auto ticket = expert_claim<Columns>(index / Columns, index % Columns, 1, claims, true);
            assert(ticket.claim < claims and ticket.column / Columns == 1);
            assert(ticket.column == Columns + next.at(ticket.claim));
            ++ next[ticket.claim];
        }
        for (uint32_t claim = 0; claim < claims; ++ claim)
            assert(next[claim] == Columns);
    }
}

void check_expert_queue() {
    constexpr uint32_t first = 40, second = 28, capacity = 128;
    static_assert(expert_queue_ticket<first, second>(1743, 54, true).linear1);
    static_assert(not expert_queue_ticket<first, second>(1744, 54, true).linear1);
    static_assert(expert_queue_ticket<first, second>(1776, 54, true).index == 1744);
    static_assert(expert_queue_ticket<first, second>(2159, 54, false).linear1);
    static_assert(not expert_queue_ticket<first, second>(2160, 54, false).linear1);
    for (uint32_t claims = 1; claims <= capacity; ++ claims) {
        for (const bool extend : {false, true}) {
            if (extend and claims < 15)
                continue;
            std::array<uint32_t, capacity> produced{}, consumed{};
            ExpertStripeRotation rotation;
            if (claims >= 30) {
                const auto length = std::min(4u, claims - 28u);
                rotation.record(27u + length, length);
                rotation.record(28u + length, 1u);
            }
            uint32_t issued_first = 0, issued_second = 0;
            for (uint32_t index = 0; index < claims * (first + second); ++ index) {
                const auto sparse = expert_queue_ticket<first, second>(index, claims, false);
                assert(sparse.linear1 == (index < claims * first));
                assert(sparse.index == (sparse.linear1 ? index : index - claims * first));
                const auto task = expert_queue_ticket<first, second>(index, claims, true);
                const auto columns = task.linear1 ? first : second;
                const auto linear = task.index / columns, column = task.index % columns;
                assert(linear < claims);
                auto ticket = task.linear1 ? expert_claim<first>(linear, column, 0, claims, extend) :
                                             expert_claim<second>(linear, column, 0, claims, extend);
                assert(ticket.column < columns and ticket.claim < claims);
                if (extend and linear < 28) {
                    const auto end = linear < 15 ? 15u : claims >= 28 ? 28u : linear + 1u;
                    assert(ticket.claim_end == end);
                }
                ticket.claim = rotated_claim(rotation, ticket.claim);
                if (task.linear1) {
                    assert(task.index == issued_first);
                    ++ issued_first;
                    assert(produced.at(ticket.claim) == ticket.column);
                    ++ produced[ticket.claim];
                } else {
                    assert(task.index == issued_second);
                    ++ issued_second;
                    assert(issued_first >= ticket.claim_end * first);
                    assert(produced.at(ticket.claim) == first);
                    assert(consumed.at(ticket.claim) == ticket.column);
                    ++ consumed[ticket.claim];
                }
            }
            assert(issued_first == claims * first and issued_second == claims * second);
            for (uint32_t claim = 0; claim < claims; ++ claim)
                assert(produced[claim] == first and consumed[claim] == second);
        }
    }
    for (const auto claims : {255u, 512u, 1023u, 65535u}) {
        uint32_t issued_first = 0, issued_second = 0;
        for (uint32_t index = 0; index < claims * (first + second); ++ index) {
            const auto task = expert_queue_ticket<first, second>(index, claims, true);
            if (task.linear1) {
                assert(task.index == issued_first);
                ++ issued_first;
            } else {
                assert(task.index == issued_second);
                const auto end = std::min(claims, task.index / second + kExpertStripe + 1u);
                assert(issued_first >= end * first);
                ++ issued_second;
            }
        }
        assert(issued_first == claims * first and issued_second == claims * second);
    }
}

template <uint32_t Domains>
void check_expert_stripes() {
    constexpr uint32_t first_columns = 40 / Domains, second_columns = 28 / Domains;
    constexpr uint32_t experts = 64;
    uint32_t rotations = 0;
    for (uint32_t total = 1; total <= experts; ++ total) {
        std::array<uint32_t, experts + 1> ends{};
        std::array<uint32_t, experts> counts{};
        uint32_t remaining = total;
        ExpertStripeRotation rotation;
        constexpr std::array<uint32_t, 9> tails{1, 63, 65, 127, 129, 256, 320, 384, 512};
        constexpr std::array<uint32_t, 4> triples{193, 255, 321, 383};
        for (uint32_t index = 0; index < experts; ++ index) {
            const auto claims = index == experts - 1 ? remaining : std::min(remaining, (index + total) % 3u);
            remaining -= claims;
            if (claims >= 2 and (index + total) % 2u == 0)
                counts[index] = (claims - 2u) * 512u + triples[index % triples.size()];
            else
                counts[index] = claims == 0 ? 0 : (claims - 1) * 512 + tails[(index + total) % tails.size()];
            ends[index + 1] = ends[index] + expert_extent<256, 64>(counts[index]);
            rotation.record(ends[index + 1] & 0xffffu, claims);
        }
        assert((ends.back() & 0xffffu) == total);
        std::array<uint32_t, experts> last_l1{};
        for (bool linear1 : {true, false}) {
            const auto columns = linear1 ? first_columns : second_columns;
            std::array<bool, experts * 40> seen{};
            for (uint32_t domain = 0; domain < Domains; ++ domain) {
                for (uint32_t ticket = 0; ticket < total * columns; ++ ticket) {
                    const auto linear = ticket / columns, column = ticket % columns;
                    auto claim = linear1 ? expert_claim<first_columns>(linear, column, domain, total) :
                                           expert_claim<second_columns>(linear, column, domain, total);
                    assert(claim.claim < total and claim.column / columns == domain);
                    assert(claim.claim_end > linear and claim.claim_end <= total);
                    const auto original = claim.claim;
                    claim.claim = rotated_claim(rotation, original);
                    rotations += uint32_t(claim.claim != original);
                    auto& visited = seen.at(claim.claim * columns * Domains + claim.column);
                    assert(not visited);
                    visited = true;
                    uint32_t owner = 0;
                    while ((ends.at(owner + 1) & 0xffffu) <= claim.claim)
                        ++ owner;
                    const ExpertPlan plan{counts[owner]};
                    const auto tile = expert_tile(ends[owner], plan, claim);
                    assert(tile.row < plan.rows() and tile.column == claim.column);
                    assert(tile.pool >= (ends[owner] >> 16) and tile.pool < (ends[owner + 1] >> 16));
                    assert(tile.row / 2 + (ends[owner] & 0xffffu) == claim.claim);
                    assert(tile.pool == (ends[owner] >> 16) + plan.offset(tile.row) / 64);
                    if (linear / kExpertStripe == total / kExpertStripe) {
                        assert(original == linear and claim.column == domain * columns + column);
                        assert(claim.claim_end == linear + 1);
                    } else {
                        const auto run = linear < kExpertStripe ? 1u : 2u;
                        assert(original % kExpertStripe == ticket / run % kExpertStripe);
                        assert(claim.column % run == ticket % run);
                    }
                    if (linear1)
                        last_l1[claim.claim] = std::max(last_l1[claim.claim], ticket + 1);
                    else
                        assert(last_l1[claim.claim] <= tile.claim_end * first_columns);
                }
            }
            for (uint32_t index = 0; index < total * columns * Domains; ++ index)
                assert(seen[index]);
        }
    }
    assert(rotations > 0);
}

template <uint32_t StoreRows>
void check_epilogue_rows() {
    for (uint32_t rows = 1; rows <= 256; ++ rows) {
        const auto span = ExpertPlan::epilogue_span(rows);
        assert(span % 32 == 0 and span <= 128 and span * 2 >= rows);
        std::array<uint32_t, 256> visits{};
        uint32_t stores = 0;
        for (uint32_t group = 0; group < 2; ++ group) {
            const auto start = group * span;
            const auto valid = start < rows ? std::min(rows - start, span) : 0u;
            for (uint32_t offset = 0; offset < valid; offset += StoreRows) {
                ++ stores;
                for (uint32_t lane = 0; lane < StoreRows; ++ lane)
                    ++ visits.at(start + offset + lane);
            }
        }
        assert(stores == (rows + StoreRows - 1) / StoreRows);
        for (uint32_t row = 0; row < 256; ++ row)
            assert(visits[row] == uint32_t(row < stores * StoreRows));
    }
}

void check_writeback_rows() {
    constexpr uint32_t width = 16;
    for (uint32_t rows = 1; rows <= 256; ++ rows) {
        const auto span = ExpertPlan::epilogue_span(rows);
        for (const auto bank : {0u, 1u}) {
            for (const bool handoff : {false, true}) {
                if (handoff and rows != 256)
                    continue;
                std::array<bool, 256> written{};
                for (uint32_t group = 0; group < 2; ++ group) {
                    const auto start = group * span;
                    const auto valid = start < rows ? std::min(rows - start, span) : 0u;
                    const auto blocks = (valid + width - 1) / width;
                    assert(blocks <= 8);
                    for (uint32_t block = 0; block < blocks; ++ block) {
                        const auto base = ExpertPlan::store_row(block, width, start, group, bank, handoff);
                        assert(base < rows and base % width == 0);
                        for (uint32_t atom = 0; atom < 2; ++ atom) {
                            for (uint32_t warp = 0; warp < 4; ++ warp) {
                                for (uint32_t half = 0; half < 2; ++ half) {
                                    const auto row = base + atom * 8 + warp * 2 + half;
                                    if (row < rows) {
                                        assert(not written.at(row));
                                        written[row] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                assert(std::count(written.begin(), written.end(), true) == rows);
            }
        }
    }
}

void check_depth_transitions() {
    using Windows = FixedWindows<5>;
    static_assert(Windows::kMaxStages == 9);
    struct Shape {
        uint32_t rows, first_rows;
        bool paired;
    };
    constexpr std::array<Shape, 9> shapes{{
        {256, 256, false}, {256, 256, true}, {128, 128, false}, {128, 128, true},
        {64, 64, false}, {64, 64, true}, {256, 64, true}, {256, 128, true}, {128, 16, true}
    }};
    constexpr uint32_t modes = 2 * shapes.size();
    for (uint32_t sequence = 0; sequence < modes * modes * modes * modes; ++ sequence) {
        Windows windows, activations, weights;
        std::array<uint32_t, Windows::kMaxStages> generations{}, resident{};
        std::array<uint32_t, Windows::kMaxStages> last_weight{};
        auto remaining = sequence;
        uint32_t depth = 5, weight_depth = 6, position = 0, weight_base = 0;
        for (uint32_t step = 0; step < 4; ++ step) {
            const auto mode = remaining % modes;
            remaining /= modes;
            const auto [rows, first_rows, paired] = shapes[mode / 2];
            const bool extra = rows == 256 and first_rows <= 64;
            const auto next = rows == 256 ? 5u : rows == 128 ? 7u : 9u;
            const bool linear1 = mode & 1u;
            const auto previous = windows;
            const auto previous_generations = generations;
            const auto previous_weights = last_weight;
            const auto active = next == depth ? 0u : (1u << depth) - 1u;
            constexpr auto max_blocks = 2 * (7168 / 256);
            std::array<uint32_t, max_blocks> slots{}, phases{}, weight_slots{};
            const auto check_loader = [&](Windows& loader, bool load_weights) {
                auto live = active;
                auto cycles = previous_generations;
                uint32_t waited = Windows::kMaxStages;
                const auto wait = [&](uint32_t stage, uint32_t phase) {
                    assert(stage == loader.slot or (stage < depth and (live & (1u << stage))));
                    assert(phase == ((cycles.at(stage) & 1u) ^ 1u));
                    live &= ~(1u << stage);
                    waited = stage;
                };
                loader.prepare(rows, wait, load_weights, load_weights ? 0u : first_rows);
                auto expected_live = active;
                if (active)
                    assert(live & 1u);
                uint32_t issued = 0;
                const auto overlaps = [](uint32_t start, uint32_t size, uint32_t other, uint32_t length) {
                    return start < other + length and other < start + size;
                };
                loader.visit(linear1, paired, [&](uint32_t begin, uint32_t end, bool, bool) {
                    uint32_t cursor = begin;
                    loader.load(begin, end, [&](uint32_t block) {
                        assert(block == cursor and block < end);
                        assert(waited == loader.slot and loader.phase == (cycles.at(waited) & 1u));
                        ++ cycles[waited];
                        waited = Windows::kMaxStages;
                        ++ cursor;
                        if (load_weights) {
                            assert(slots.at(issued) == loader.slot and phases.at(issued) == loader.phase);
                            weight_slots.at(issued) = loader.weight_slot();
                        } else {
                            slots.at(issued) = loader.slot;
                            phases.at(issued) = loader.phase;
                        }
                        ++ issued;
                        assert((live & (1u << loader.slot)) == 0);
                        if (issued > Windows::kTransitionStages) {
                            assert(live == 0);
                            return;
                        }
                        assert(block < Windows::kTransitionStages);
                        const auto bytes = load_weights ? 16u : first_rows / 16u;
                        const auto scale = load_weights or first_rows <= 128 ? 2u : 4u;
                        const auto start = load_weights ? 36u + loader.weight_slot() * 16u : loader.slot * (rows / 16u);
                        const auto sf_start = load_weights ? 18u + loader.weight_slot() * 2u : loader.slot * (rows == 256 ? 4u : 2u);
                        const auto old_bytes = 16u >> previous.shift, old_scale = previous.shift ? 2u : 4u;
                        expected_live &= ~(1u << loader.slot);
                        for (uint32_t old = 0; old < depth; ++ old) {
                            if (overlaps(start, bytes, old * old_bytes, old_bytes) or
                                overlaps(sf_start, scale, old * old_scale, old_scale))
                                expected_live &= ~(1u << old);
                            if (not (live & (1u << old)))
                                continue;
                            assert(expected_live & (1u << old));
                            assert(not overlaps(start, bytes, 36u + previous_weights[old] * 16u, 16u));
                            assert(not overlaps(sf_start, scale, 18u + previous_weights[old] * 2u, 2u));
                        }
                        if (not load_weights)
                            assert(live == expected_live);
                    }, wait);
                    assert(cursor == end and live == 0);
                }, extra);
                assert(issued == (linear1 ? 28u : 20u) * (1u + uint32_t(paired)));
            };
            check_loader(activations, false);
            check_loader(weights, true);
            windows.prepare(rows, [](uint32_t, uint32_t) {});
            if (next != depth) {
                position = 0;
                depth = next;
                weight_depth = std::max(6u, depth);
                const auto prior = previous.weight_slot();
                const auto first = prior >= 3u and prior <= 7u ? prior : 3u;
                weight_base = first + weight_depth - Windows::kMaxStages;
            }
            assert(windows.act_depth() == depth and windows.weight_depth() == weight_depth);
            assert(depth * (rows / 16u) + weight_depth * 16u <= 180u);
            assert(depth * (rows == 256 ? 4u : 2u) + weight_depth * 2u <= 36u);
            uint32_t progress[2]{}, consumed = 0, retired = 0, extra_uses = 0;
            std::array<uint32_t, Windows::kMaxStages> last_read{}, release{};
            windows.visit(linear1, paired, [&](uint32_t begin, uint32_t end, bool replay, bool final_window) {
                assert(begin == progress[replay] and end > begin);
                assert(not paired or end - begin <= weight_depth);
                assert(final_window or end % 3u == 0);
                progress[replay] = end;
                const auto span = extra and not replay and end - begin == 6u ? 6u : depth;
                for (uint32_t block = begin; block < end; ++ block) {
                    const auto slot = position;
                    const auto weight = (weight_base + block) % weight_depth;
                    if (depth == 5u and slot == 5u) {
                        assert(extra and not replay and end - begin == 6u);
                        assert(slot * 16u + 4u <= 84u and slot * 4u + 2u <= 24u);
                        ++ extra_uses;
                    }
                    assert(windows.slot == slot and windows.phase == (generations.at(slot) & 1u));
                    assert(windows.weight == weight);
                    assert(windows.weight_slot() == weight + Windows::kMaxStages - weight_depth);
                    assert(slots.at(consumed) == slot and phases.at(consumed) == windows.phase);
                    assert(weight_slots.at(consumed) == windows.weight_slot());
                    retired = std::max(retired, release.at(slot));
                    if (not replay)
                        assert(last_read.at(weight) <= retired);
                    ++ consumed;
                    release[slot] = last_read[weight] = consumed;
                    last_weight[slot] = windows.weight_slot();
                    assert(resident.at(weight) == (replay ? block + 1 : 0));
                    resident[weight] = paired and not replay ? block + 1 : 0;
                    ++ generations[slot];
                    position = (position + 1u) % span;
                    windows.advance();
                }
                assert(position < depth);
            }, extra);
            assert(extra_uses == (extra ? (linear1 ? 4u : 2u) : 0u));
            assert(progress[0] == (linear1 ? 28u : 20u));
            assert(progress[1] == (paired ? progress[0] : 0u));
            for (const auto& loader : {activations, weights}) {
                assert(loader.slot == windows.slot and loader.phase == windows.phase);
                assert(loader.weight_slot() == windows.weight_slot());
            }
            weight_base += linear1 ? 28u : 20u;
            for (const auto pending : resident)
                assert(pending == 0);
        }
    }
}

void check_tail_first() {
    for (const auto linear1 : {false, true}) {
        for (uint32_t tokens = 1; tokens <= 2048; ++ tokens) {
            const ExpertPlan plan{tokens};
            for (uint32_t claim = 0; claim < plan.claims(); ++ claim) {
                const auto row = plan.row(claim);
                const auto valid = plan.offset(row + 1u) - plan.offset(row);
                if (valid == 256 or plan.leading_rows(row) == 0)
                    continue;
                const TaskInfo<false, true> last(linear1 ? BlockPhase::Linear1 : BlockPhase::Linear2,
                    3, row, 7, plan.offset(row) / 64, valid, linear1 ? 10240 : 7168,
                    linear1 ? 7168 : 5120, plan.rows(), plan.leading_rows(row));
                const auto first = last.first_in_pair(256);
                assert(last.shares_weight() and first.valid_m >= valid);
                FixedWindows<5> windows;
                windows.prepare(last.max_rows(), [](uint32_t, uint32_t) {});
                uint32_t progress[2]{}, outputs = 0;
                windows.visit(linear1, true, [&](uint32_t begin, uint32_t end, bool replay, bool final_window) {
                    const bool leading = windows.load_leading(linear1, begin, replay, false);
                    assert(leading == replay);
                    assert(FixedWindows<7>::load_leading(linear1, begin, replay, false) == not replay);
                    assert(FixedWindows<9>::load_leading(linear1, begin, replay, true) == not replay);
                    const auto& task = leading ? first : last;
                    assert(task.pool_block_idx * 64 == plan.offset(row - uint32_t(leading)));
                    assert(begin == progress[leading]);
                    progress[leading] = end;
                    if (final_window) {
                        assert(uint32_t(leading) == outputs);
                        ++ outputs;
                    }
                });
                assert(outputs == 2 and progress[0] == progress[1] and progress[0] == last.shape_k / 256);
                const auto tail_width = last.get_umma_aligned_valid_m();
                assert(tail_width <= 128 and first.valid_m <= 256);
                assert(tail_width <= (first.valid_m > 128 ? 176u : 256u));
            }
        }
    }
}

void check_expert_scale_slots() {
    constexpr uint32_t modes = 14;
    static_assert(ExpertScaleSlots::k64(18, 3) == 3);
    static_assert(ExpertScaleSlots::k64(19, 3) == 4);
    static_assert(ExpertScaleSlots::k64(27, 3) == 4);
    for (const auto rows : {16u, 64u, 128u, 256u}) {
        for (const auto chunks : {1u, 3u}) {
            std::array<bool, 512> written{};
            const auto stores = chunks == 1 ? 6u : 2u;
            for (uint32_t slot = 0; slot < stores; ++ slot) {
                const auto base = 432u + slot * 12u * chunks;
                for (uint32_t chunk = 0; chunk < chunks; ++ chunk) {
                    const auto activation = base + chunk * (rows > 128 ? 8u : 4u);
                    const auto weight = base + chunks * 8u + chunk * 4u;
                    for (uint32_t column = 0; column < (rows > 128 ? 8u : 4u); ++ column) {
                        assert(not written.at(activation + column));
                        written[activation + column] = true;
                    }
                    for (uint32_t column = 0; column < 4; ++ column) {
                        assert(not written.at(weight + column));
                        written[weight + column] = true;
                    }
                }
            }
            assert(std::count(written.begin(), written.end(), true) == (rows > 128 ? 72 : 48));
            assert(std::none_of(written.begin(), written.begin() + 432, [](bool used) { return used; }));
            assert(std::none_of(written.begin() + 504, written.end(), [](bool used) { return used; }));
        }
    }
    for (uint32_t sequence = 0; sequence < modes * modes * modes; ++ sequence) {
        FixedWindows<5> windows;
        uint32_t previous = 0, remaining = sequence;
        const auto issue = [&](uint32_t mask) {
            assert(mask != 0 and mask < (1u << 6));
            assert((mask & previous) == 0);
            previous = mask;
        };
        for (uint32_t task = 0; task < 3; ++ task) {
            const auto mode = remaining % modes;
            remaining /= modes;
            const bool linear1 = mode & 1u, extra = mode >= 12;
            const bool paired = extra or (mode & 2u);
            const auto rows = extra ? 256u : 256u >> (mode / 4);
            windows.prepare(rows, [](uint32_t, uint32_t) {});
            uint32_t processed[2]{};
            windows.visit(linear1, paired, [&](uint32_t begin, uint32_t end, bool replay, bool final_window) {
                assert(begin % 3u == 0 and end - begin >= 3u);
                auto block = begin;
                for (; block + 2 < end; block += 3) {
                    for (uint32_t pair = 0; pair < 4; ++ pair) {
                        const auto slot = ExpertScaleSlots::k96(pair);
                        assert(slot < 2);
                        issue(7u << (3u * slot));
                        processed[replay] += 2 * 96;
                    }
                }
                assert(end - block == (final_window ? (linear1 ? 1u : 2u) : 0u));
                for (; block < end; ++ block) {
                    assert(processed[replay] == block * 256u and processed[replay] >= 3u * 256u);
                    uint32_t used = 0;
                    for (uint32_t chunk = 0; chunk < 4; ++ chunk) {
                        const auto slot = ExpertScaleSlots::k64(block, chunk);
                        assert(slot < 6 and (used & (1u << slot)) == 0);
                        used |= 1u << slot;
                        issue(1u << slot);
                        processed[replay] += 64;
                    }
                    assert((previous & 7u) == 0);
                }
            }, extra);
            assert(processed[0] == (linear1 ? 7168u : 5120u));
            assert(processed[1] == (paired ? processed[0] : 0u));
        }
    }
}

void check_overlap_handoff() {
    constexpr uint32_t tile = 256, overlap = 80, gap = tile - overlap;
    for (const auto width : {16u, 32u}) {
        const auto handoff = ExpertPlan::handoff_stores(width, overlap);
        assert(handoff == (width == 16 ? 3u : 2u));
        for (const auto bank : {0u, 1u}) {
            std::array<bool, tile> read{};
            for (uint32_t step = 0; step < tile / (2 * width); ++ step) {
                for (uint32_t group = 0; group < 2; ++ group) {
                    const auto offset = (2 * step + group) * width;
                    const auto row = ExpertPlan::store_row(step, width, group * 128, group, bank, true);
                    assert(row == (bank ? offset : tile - width - offset));
                    assert(ExpertPlan::store_row(step, width, group * 128, group, bank, false) == group * 128 + step * width);
                    for (uint32_t lane = 0; lane < width; ++ lane) {
                        const auto column = bank * gap + row + lane;
                        if (step >= handoff)
                            assert(column < gap or column >= tile);
                        assert(not read.at(row + lane));
                        read[row + lane] = true;
                    }
                }
                if (step + 1 == handoff)
                    for (uint32_t column = gap; column < tile; ++ column)
                        assert(read.at(column - bank * gap));
            }
            assert(std::all_of(read.begin(), read.end(), [](bool visited) { return visited; }));
        }
    }
}

void check_empty_phases() {
    constexpr uint32_t modes = 6;
    for (uint32_t sequence = 0; sequence < modes * modes * modes * modes * modes; ++ sequence) {
        FixedWindows<5> windows;
        std::array<bool, 2> pending{};
        std::array<uint32_t, 2> phase{};
        bool previous_wide = false;
        uint32_t cursor = 0, remaining = sequence;
        for (uint32_t task = 0; task < 5; ++ task) {
            const auto mode = remaining % modes;
            remaining /= modes;
            const bool paired = mode >= 2, compact = mode == 2 or mode == 3;
            const bool linear1 = mode != 5;
            windows.prepare(mode == 0 or mode == 2 ? 128 : 256, [](uint32_t, uint32_t) {});
            windows.visit(linear1, paired, [&](uint32_t begin, uint32_t, bool replay, bool final_window) {
                const bool wide = mode == 1 or (mode == 3 and replay) or mode >= 4;
                const bool publish = (not compact and not replay) or final_window;
                const auto pass = cursor + uint32_t(compact and replay);
                const auto bank = pass & 1u;
                const auto parity = (pass >> 1u) & 1u;
                assert(phase[bank] == parity);
                if (final_window and replay and not compact) {
                    assert(previous_wide and wide and pending[bank ^ 1u]);
                } else if (previous_wide and wide) {
                    assert((phase[bank ^ 1u] ^ 1u) == (parity ^ bank ^ 1u));
                    pending[bank ^ 1u] = false;
                }
                if (begin == 0)
                    pending[bank] = false;
                assert(not pending[bank]);
                if (publish) {
                    phase[bank] ^= 1u;
                    pending[bank] = true;
                }
                previous_wide = publish and wide;
                cursor += compact ? 2u * uint32_t(replay and final_window) : uint32_t(publish);
            });
        }
    }
}

void check_accumulator_switches() {
    for (const auto linear1 : {false, true}) {
        FixedWindows<5> windows;
        const auto total = linear1 ? 28u : 20u;
        uint32_t progress[2]{}, switches = 0;
        uint32_t active = 0, saved = 0, owner = uint32_t(not linear1);
        windows.visit(linear1, true, [&](uint32_t begin, uint32_t end, bool replay, bool final_window) {
            const auto tile = uint32_t(not windows.load_leading(linear1, begin, replay, true));
            assert(tile == owner and progress[tile] == begin and active == begin);
            progress[tile] = active = end;
            if (final_window)
                assert(tile == uint32_t(replay));
            if (not replay) {
                std::swap(active, saved);
                owner ^= 1u;
                ++ switches;
            }
        });
        assert(progress[0] == total and progress[1] == total);
        assert(active == total and saved == total);
        assert(switches == (linear1 ? 5u : 4u));
        assert(switches == windows.intermediate_swaps(linear1) + 1);
    }
}

int main() {
    check_expert_tiles();
    check_combine_rows();
    check_expert_scales();
    check_wide_tiles();
    check_stripe_rotations();
    check_extended_columns<3>();
    check_extended_columns<20>();
    check_expert_queue();
    check_expert_stripes<1>();
    check_expert_stripes<2>();
    check_epilogue_rows<32>();
    check_epilogue_rows<16>();
    check_writeback_rows();
    check_depth_transitions();
    check_tail_first();
    check_expert_scale_slots();
    check_overlap_handoff();
    check_empty_phases();
    check_accumulator_switches();
    static_assert(paired_startup_experts(73, 40) == 8);
    static_assert(paired_startup_experts(40, 40) == 4);
    static_assert(not paired_startup_candidate(0));
    static_assert(paired_startup_candidate(1) and paired_startup_candidate(16));
    static_assert(not paired_startup_candidate(17));
    static_assert(paired_warmup_waves(0, 0) == 0);
    static_assert(paired_warmup_waves(1, 31) == 21);
    static_assert(paired_warmup_waves(1, 33) == 22);
    static_assert(paired_warmup_waves(25, 33) == 25);
    check_prefixes();
    check_stripes<20>();
    check_stripes<14>();
    check_dependencies();
    check_vertical<64>();
    check_vertical<128>();
    check_windows<9>({6, 12, 21, 28}, {6, 12, 20});
    check_windows<7>({6, 12, 18, 24, 28}, {6, 12, 15, 20});
    check_windows<5>({6, 12, 18, 24, 28}, {6, 12, 15, 20});
    static_assert(paired_barrier_bytes(64) == 32 and paired_barrier_bytes(128) == 16);
    static_assert(paired_epilogue_stages(256) == 2 and paired_barrier_bytes(256) == 0);
}
