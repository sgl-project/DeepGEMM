// Host-only test. Compile as C++ with CUDA, CUTLASS and DeepGEMM include paths.
// stdin rows: ranks experts capacity topk hidden intermediate native_ring mig_ring l2_gran slots
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <utility>
#define DG_HOST_ASSERT(cond) assert(cond)
#define DG_SM90_DYNAMIC_MIGRATION 1
#include <cuda_runtime.h>
#include <deep_gemm/layout/sm90_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm::layout;

static void check(uint32_t r, uint32_t e, uint32_t c, uint32_t k, uint32_t h, uint32_t i,
                  uint32_t nr, uint32_t mr, uint32_t gran, uint32_t q) {
    SM90FP8FP4SharedMigrationLayout s(r, e, c, k, h, i, nr, mr, gran, q);
    SM90FP8FP4Workspace native(nullptr, r, e, c, k, nr);
    auto addr = [](auto* p) { return reinterpret_cast<uintptr_t>(p); };
    const uint64_t n = nr ? nr : native.num_max_pool_tokens;
    const uint64_t cap = c;
    const auto split = native.get_num_bytes() + cap * (h + h / 32 + 12 * k + 2 * k * h) +
                       n * (h + i + 4 + h / 16 + i * 8 / gran);
    assert(s.native_workspace_end == native.get_num_bytes());
    assert(s.native_splitk_flags_offset == split);
    assert(s.native_total_bytes == split + 512 + (4 << 20));
    assert(s.tail_workspace_offset % 1024 == 0 && s.tail_workspace_offset >= s.native_total_bytes);

    SM90FP8FP4Workspace mig(reinterpret_cast<void*>(s.tail_workspace_offset), r, e, c, k, mr, q);
    mig.shared_native_src_ptr = reinterpret_cast<uint32_t*>(s.native_src_offset);
    const uint64_t m = mr ? mr : mig.num_max_pool_tokens;
    std::pair<uint64_t, uint64_t> regions[] = {
        {s.combine_token, cap * k * h * 2}, {s.l1_token, m * h}, {s.l2_token, m * i},
        {s.input_token, cap * h}, {s.l1_sf, m * h / 16}, {s.l2_sf, m * i * 8 / gran},
        {s.input_sf, cap * h / 32}, {s.input_topk_idx, cap * k * 8},
        {s.input_topk_weights, cap * k * 4}, {s.l1_topk_weights, m * 4},
    };
    auto cursor = native.get_num_bytes();
    for (auto [off, bytes] : regions) {
        assert(off % 1024 == 0 && off >= cursor && off + bytes <= s.tail_workspace_offset);
        assert(off + bytes <= split || off >= split + 512);
        cursor = off + bytes;
    }
    const auto stride = cap * r * r * sizeof(uint32_t);
    assert(s.native_src_offset == addr(native.get_src_token_topk_idx_ptr()));
    assert(s.native_src_offset + (e / r) * stride == addr(native.get_token_src_metadata_ptr()));
    const auto borrowed_base = addr(mig.get_l2_empty_count_ptr(mig.num_ring_blocks));
    for (uint32_t j = 0; j < e / r + q; ++j) {
        for (uint32_t rank = 0; rank < r; ++rank) {
            for (uint32_t t : {0u, r * c - 1}) {
                const auto ptr = addr(mig.get_src_token_topk_idx_ptr(j, rank, t));
                const auto expected = j < e / r ? addr(native.get_src_token_topk_idx_ptr(j, rank, t)) :
                    borrowed_base + (j - e / r) * stride + (rank * r * c + t) * sizeof(uint32_t);
                assert(ptr == expected);
            }
        }
    }
    assert(borrowed_base > s.tail_workspace_offset);
    assert(borrowed_base + q * stride == addr(mig.get_token_src_metadata_ptr()));
    assert(addr(mig.get_expert_done_flag_ptr_bank0()) ==
           borrowed_base + q * stride + mig.num_max_pool_tokens * sizeof(TokenSrcMetadata));
    assert(addr(mig.get_t2_bank1_recv_count_ptr()) + mig.get_t2_bank1_bytes() <= s.total_bytes);
    assert(addr(mig.get_end_ptr()) == s.total_bytes && s.total_bytes % 1024 == 0);
    std::cout << s.native_total_bytes << ' ' << s.total_bytes << ' ' << split;
    for (auto [off, bytes] : regions)
        std::cout << ' ' << off;
    std::cout << '\n';
}

int main() {
    uint32_t r, e, c, k, h, i, nr, mr, gran, q;
    int count = 0;
    while (std::cin >> r >> e >> c >> k >> h >> i >> nr >> mr >> gran >> q) {
        check(r, e, c, k, h, i, nr, mr, gran, q);
        ++count;
    }
    return count && std::cin.eof() ? 0 : 1;
}
