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

using WindowEnds = std::array<uint32_t, 5>;

template <uint32_t Depth>
void check_windows(WindowEnds linear1_ends, WindowEnds linear2_ends) {
    for (uint32_t seed = 0; seed < Depth; ++ seed) {
        for (uint32_t sequence = 0; sequence < 4096; ++ sequence) {
            FixedWindows<Depth> windows;
            std::array<uint32_t, Depth> generations{}, resident{};
            uint32_t base = seed + Depth * (sequence & 1u);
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
                    assert(paired ? end - begin <= Depth and end == ends.at(window) : end == blocks);
                    for (uint32_t block = begin; block < end; ++ block) {
                        const auto slot = (base + block) % Depth;
                        assert(windows.slot == slot and windows.phase == (generations[slot] & 1u));
                        assert(resident[slot] == (replay ? block + 1 : 0));
                        resident[slot] = paired and not replay ? block + 1 : 0;
                        ++ generations[slot];
                        windows.advance();
                    }
                    progress[replay] = end;
                    completed[replay] += final_window;
                    expect_replay = paired and not replay;
                    window += replay;
                });
                assert(not expect_replay and completed[0] == 1 and completed[1] == uint32_t(paired));
                assert(progress[0] == blocks and progress[1] == (paired ? blocks : 0));
                for (const auto pending : resident)
                    assert(pending == 0);
                base += blocks;
                assert(windows.slot == base % Depth and windows.phase == (generations[base % Depth] & 1u));
            }
        }
    }
}

int main() {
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
    static_assert(paired_barrier_bytes(64) == 32 and paired_barrier_bytes(128) == 16);
}
