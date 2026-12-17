#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#define DG_HOST_ASSERT(cond) assert(cond)
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

using namespace deep_gemm::sched;

template <uint32_t BlockM, uint32_t LocalN>
void check_tiles() {
    for (uint32_t rows = 1; rows <= 4; ++ rows) {
        std::array<bool, 4 * LocalN> visited{};
        for (uint32_t ticket = 0; ticket < rows * LocalN; ticket += 2) {
            const auto tile = paired_tile<LocalN>(ticket / LocalN, ticket % LocalN, rows);
            assert(tile.m < rows and tile.n < LocalN);
            const auto valid = tile.m + 1 == rows ? 1u : BlockM;
            const TaskInfo<false> second(BlockPhase::Linear1, 2, tile.m, LocalN + tile.n,
                                         7 + tile.m, valid, 4 * LocalN * 128, 4096, rows);
            const auto first = second.first_in_pair(BlockM);
            assert((first.m_block_idx == second.m_block_idx) != (first.n_cluster_idx == second.n_cluster_idx));
            for (const auto& task : {first, second}) {
                assert(task.m_block_idx < rows and task.n_cluster_idx / LocalN == 1);
                assert(task.pool_block_idx == 7u + task.m_block_idx);
                assert(task.valid_m == (task.m_block_idx + 1u == rows ? 1u : BlockM));
                auto& seen = visited[task.m_block_idx * LocalN + task.n_cluster_idx % LocalN];
                assert(not seen);
                seen = true;
            }
        }
    }
}

template <uint32_t Stages>
void check_ring() {
    PairedPass<Stages> pass;
    uint32_t slot = 0, base = 0;
    std::array<uint32_t, Stages> generations{};
    for (uint32_t blocks = 1; blocks <= 64; ++ blocks) {
        for (const bool share_b : {false, false, true, true}) {
            const auto run = [&](uint32_t begin, uint32_t end, bool refill) {
                assert(pass.needs_task() == (begin == 0 and not refill));
                pass.next(blocks, slot);
                assert(pass.begin == begin and pass.end == end and pass.total == blocks);
                assert(pass.first != refill and pass.refill == refill);
                assert(pass.keep_activation(share_b) == (refill and not share_b));
                assert(pass.keep_weight(share_b) == (refill and share_b));
                assert(end - begin <= Stages and (end == blocks or end % 3 == 0));
                for (uint32_t block = begin; block < end; ++ block) {
                    const auto index = base + block;
                    assert(slot == index % Stages);
                    assert(generations[slot] == 2 * (index / Stages) + pass.refill);
                    ++ generations[slot];
                    if (++ slot == Stages)
                        slot = 0;
                }
            };

            for (uint32_t begin = 0; begin < blocks; ) {
                auto end = blocks;
                if (blocks - begin > Stages) {
                    const auto last_k96_group = (blocks / 3 - 1) * 3;
                    end = std::min(begin + Stages / 3 * 3, last_k96_group);
                }
                run(begin, end, false);
                run(begin, end, true);
                begin = end;
            }
            assert(pass.needs_task());
            base += blocks;
        }
    }
}

int main() {
    check_tiles<64, 20>();
    check_tiles<128, 14>();
    check_ring<9>();
    check_ring<7>();
    static_assert(paired_barrier_bytes(64) == 32 and paired_barrier_bytes(128) == 16);
}
