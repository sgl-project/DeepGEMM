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

template <uint32_t BlockM>
void check_ring() {
    using Ring = PairedLoadRing<BlockM>;
    constexpr auto extra = Ring::kSharedADepth;
    for (uint32_t sequence = 0; sequence < 256; ++ sequence) {
        Ring ring;
        std::array<uint32_t, Ring::kSharedBDepth> generation{}, waited{};
        struct Owner { uint32_t slot, generation; };
        std::array<Owner, Ring::kDataBytes / Ring::kActBytes> pages{};
        for (uint32_t step = 0; step < 4; ++ step) {
            const auto claim = sequence >> (2 * step);
            const bool share_b = claim & 1;
            if (ring.begin(share_b))
                waited[extra] = generation[extra];
            assert(ring.depth == extra + uint32_t(share_b));
            for (uint32_t block = 0; block < ((claim & 2) ? 28u : 20u); ++ block) {
                const auto slot = ring.idx;
                assert(slot < ring.depth and ring.phase == (generation[slot] & 1u));
                waited[slot] = generation[slot] ++;
                const auto write = [&](uint32_t offset, uint32_t bytes) {
                    assert(offset % Ring::kActBytes == 0 and offset + bytes <= Ring::kDataBytes);
                    for (uint32_t pos = offset; pos < offset + bytes; pos += Ring::kActBytes) {
                        auto& owner = pages[pos / Ring::kActBytes];
                        assert(waited[owner.slot] >= owner.generation);
                        owner = {slot, generation[slot]};
                    }
                };
                write(Ring::act(slot), Ring::kActBytes);
                write(Ring::weight(slot), Ring::kWeightBytes);
                if (share_b)
                    write(Ring::first_act(slot), Ring::kActBytes);
                else
                    write(Ring::first_weight(slot), Ring::kWeightBytes);
                ring = ring.next();
            }
        }
    }
}

int main() {
    check_tiles<64, 20>();
    check_tiles<128, 14>();
    check_ring<64>();
    check_ring<128>();
}
