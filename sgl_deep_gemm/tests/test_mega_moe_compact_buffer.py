# FP8xFP4 MegaMoE, one-rank group: the compact buffer (`exact_num_max_tokens`, `max_block_m`) and the row-shuffled
# (trtllm-gen) weight layout.
#
# Usage: python3 test_mega_moe_compact_buffer.py

import os
import socket
import tempfile

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.testing import calc_diff
from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
from deep_gemm.utils.dist import dist_print, init_dist

# `layout::kCandidateBlockM` and `sched::kOneRankMaskMaxTokens`
CANDIDATE_BLOCK_MS = (8, 16, 32, 64, 96, 128, 192, 240)
ONE_RANK_MASK_MAX_TOKENS = 128


def _cast_fp4(weights: torch.Tensor):
    num_groups, n, k = weights.shape
    data = torch.empty((num_groups, n, k // 2), dtype=torch.int8, device='cuda')
    scale = torch.empty((num_groups, n, k // 32), dtype=torch.float, device='cuda')
    for i in range(num_groups):
        data[i], scale[i] = per_token_cast_to_fp4(weights[i], use_ue8m0=True, gran_k=32)
    return data, scale


def _cast_fp4_for_mega_moe(weights: torch.Tensor):
    data, scale = _cast_fp4(weights)
    return data, deep_gemm.transform_sf_into_required_layout(scale, data.size(1), data.size(2) * 2, (1, 32), data.size(0))


def _max_pool_blocks(num_routed_tokens: int, num_experts: int, block_m: int) -> int:
    # `sched::get_num_max_pool_blocks`
    num_nonempty = min(num_experts, num_routed_tokens)
    return num_nonempty + (num_routed_tokens - num_nonempty) // block_m


def _most_pool_blocks_routing(num_tokens: int, num_experts: int, num_topk: int, block_m: int) -> torch.Tensor:
    # Distinct ids per token that reach `_max_pool_blocks`: every expert gets one token, then as many as possible
    # get `block_m` more (an extra block each); expert `e`'s tokens are consecutive cells of a token-major cycle
    num_routed = num_tokens * num_topk
    counts = [1] * num_experts
    for e in range((num_routed - num_experts) // block_m):
        counts[e] += block_m
    for i in range(num_routed - sum(counts)):
        counts[num_experts - 1 - i % num_experts] += 1
    assert sum(counts) == num_routed and max(counts) <= num_tokens
    cells = torch.cat([torch.full((c,), e, dtype=torch.long) for e, c in enumerate(counts)])
    return cells.view(num_topk, num_tokens).T.contiguous().cuda()


def _stage(buffer, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor):
    num_tokens = x.size(0)
    x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    buffer.x[:num_tokens].copy_(x_fp8)
    buffer.x_sf[:num_tokens].copy_(x_sf)
    buffer.topk_idx[:num_tokens].copy_(ids)
    buffer.topk_weights[:num_tokens].copy_(weights)


def _call(buffer, l1, l2, num_tokens: int, hidden: int, **kwargs) -> torch.Tensor:
    y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    deep_gemm.fp8_fp4_mega_moe(y, l1, l2, buffer, activation='situ', **kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(y.float()).all()
    return y


def _expect_value_error(fn, what: str):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f'{what} must raise ValueError')


def test_compact_buffer(group):
    # The K3.1 EP8 rank shape: 112 experts, top-16, hidden 3584, intermediate 3072, a 256-row buffer for 64-row tiles
    num_experts, num_topk, hidden, intermediate_hidden = 112, 16, 3584, 3072
    num_rows, max_block_m = 256, 64

    args = (group, num_experts, num_rows, num_topk, hidden, intermediate_hidden)
    _expect_value_error(lambda: deep_gemm.SymmBuffer(*args[:2], 200, *args[3:], activation='situ',
                                                     exact_num_max_tokens=True), '200 exact rows')
    _expect_value_error(lambda: deep_gemm.SymmBuffer(*args, activation='situ', max_block_m=48), '`max_block_m=48`')
    _expect_value_error(lambda: deep_gemm.SymmBuffer(*args, mma_type='bf16xbf16', exact_num_max_tokens=True),
                        'the BF16 compact buffer')

    torch.manual_seed(0)
    l1, l2 = deep_gemm.transform_weights_for_mega_moe(
        _cast_fp4_for_mega_moe(torch.randn((num_experts, 2 * intermediate_hidden, hidden), dtype=torch.bfloat16, device='cuda') / hidden ** 0.5),
        _cast_fp4_for_mega_moe(torch.randn((num_experts, hidden, intermediate_hidden), dtype=torch.bfloat16, device='cuda') / intermediate_hidden ** 0.5),
        activation='situ')

    def inputs(num_tokens: int, seed: int):
        g = torch.Generator(device='cuda').manual_seed(seed)
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda', generator=g)
        ids = torch.rand((num_tokens, num_experts), device='cuda', generator=g).topk(num_topk, dim=-1).indices
        return x, ids, torch.rand((num_tokens, num_topk), device='cuda', generator=g)

    # Both pulls: the SIMT pull takes the one-rank token masks, whose calls must not wrap the ring
    for simt_pull in (None, '1'):
        os.environ.pop('DG_MEGA_MOE_SIMT_PULL', None)
        if simt_pull is not None:
            os.environ['DG_MEGA_MOE_SIMT_PULL'] = simt_pull
        compact = deep_gemm.SymmBuffer(*args, activation='situ', exact_num_max_tokens=True, max_block_m=max_block_m)
        assert compact.num_max_tokens_per_rank == num_rows and compact.x.size(0) == num_rows
        num_ring_tokens = compact.l1_acts.size(0)
        if simt_pull == '1':
            num_mask_routed = min(num_rows, ONE_RANK_MASK_MAX_TOKENS) * num_topk
            for block_m in CANDIDATE_BLOCK_MS:
                if block_m <= max_block_m:
                    assert num_ring_tokens // block_m >= _max_pool_blocks(num_mask_routed, num_experts, block_m), \
                        f'{num_ring_tokens}-row ring cannot hold a token-mask call at BLOCK_M {block_m}'
        full = deep_gemm.SymmBuffer(*args[:2], 1920, *args[3:], activation='situ')

        for num_tokens in (1, 5, 16, 64, 128, 129, num_rows):
            x, ids, weights = inputs(num_tokens, 100 + num_tokens)
            block_m = deep_gemm.get_block_m_for_mega_moe(1, num_experts, num_rows, num_tokens, num_topk)
            assert block_m <= max_block_m
            if num_tokens == ONE_RANK_MASK_MAX_TOKENS:
                # The most pool blocks a token-mask call can have: 142 blocks of 64, which wrapped the ring this buffer
                # had before it was sized for the token masks (5,760 rows on 148 SMs, 7,680 on 160)
                ids = _most_pool_blocks_routing(num_tokens, num_experts, num_topk, block_m)
                counts = torch.bincount(ids.flatten(), minlength=num_experts)
                num_pool_blocks = int(((counts + block_m - 1) // block_m).sum())
                assert block_m == 64 and num_pool_blocks == _max_pool_blocks(num_tokens * num_topk, num_experts, block_m) == 142
            _stage(compact, x, ids, weights)
            y = _call(compact, l1, l2, num_tokens, hidden)
            _stage(full, x, ids, weights)
            assert torch.equal(y, _call(full, l1, l2, num_tokens, hidden)), \
                f'the compact buffer changed the output: {num_tokens} tokens, SIMT pull {simt_pull}'
        compact.destroy()
        full.destroy()
        dist_print(f'compact buffer ({num_ring_tokens}-row ring, SIMT pull {simt_pull or "arch default"}) '
                   f'== 1920-row buffer', once_in_node=True)
    os.environ.pop('DG_MEGA_MOE_SIMT_PULL', None)


def _to_row_shuffled(data: torch.Tensor, scale: torch.Tensor, is_l1: bool):
    """Canonical `[E, N, K / 2]` FP4 rows (L1 `[gate | up]`) and float per-32 SFs to `MegaMoEWeightLayout::RowShuffled`."""
    num_groups, n, half_k = data.shape
    idx = torch.arange(n, device=data.device)
    if is_l1:
        # Per 16 pairs: [u0 u2 .. u14, g0 g2 .. g14, u1 u3 .. u15, g1 g3 .. g15]
        inter = n // 2
        pair = (idx // 32) * 16 + torch.tensor([0, 2, 4, 6, 8, 10, 12, 14] * 2 + [1, 3, 5, 7, 9, 11, 13, 15] * 2,
                                               device=data.device)[idx % 32]
        is_up = ((idx % 32) // 8) % 2 == 0
        src = torch.where(is_up, inter + pair, pair)
    else:
        # In each 32-row group, row 8 * i1 + i2 holds row 4 * i2 + i1
        i1, i2 = (idx % 32) // 8, idx % 8
        src = (idx // 32) * 32 + 4 * i2 + i1
    data, scale = data[:, src].contiguous(), scale[:, src]
    # SFs in CUTLASS 128x4 atoms: `[N / 128][K / 128][128 words]`, word 4 * (row % 32) + (row / 32) % 4
    ue8m0 = (scale.view(torch.int) >> 23).to(torch.uint8)
    num_k_words = ue8m0.size(-1) // 4
    words = ue8m0.view(num_groups, n, num_k_words, 4).view(torch.int32).squeeze(-1)
    row = torch.arange(128, device=data.device)
    slot = 4 * (row % 32) + (row // 32) % 4
    atoms = torch.empty((num_groups, n // 128, num_k_words, 128), dtype=torch.int32, device=data.device)
    atoms[..., slot] = words.view(num_groups, n // 128, 128, num_k_words).permute(0, 1, 3, 2)
    return data, atoms.view(num_groups, n, num_k_words)


def test_row_shuffled(group):
    num_experts, num_topk, hidden, intermediate_hidden, num_rows = 16, 8, 1024, 512, 256
    torch.manual_seed(1)
    l1_q = _cast_fp4(torch.randn((num_experts, 2 * intermediate_hidden, hidden), dtype=torch.bfloat16, device='cuda') / hidden ** 0.5)
    l2_q = _cast_fp4(torch.randn((num_experts, hidden, intermediate_hidden), dtype=torch.bfloat16, device='cuda') / intermediate_hidden ** 0.5)
    block8 = deep_gemm.transform_weights_for_mega_moe(
        *[(d, deep_gemm.transform_sf_into_required_layout(sf, d.size(1), d.size(2) * 2, (1, 32), num_experts))
          for d, sf in (l1_q, l2_q)], activation='situ')
    shuffled = (_to_row_shuffled(*l1_q, True), _to_row_shuffled(*l2_q, False))
    buffer = deep_gemm.SymmBuffer(group, num_experts, num_rows, num_topk, hidden, intermediate_hidden,
                                  activation='situ', exact_num_max_tokens=True)

    if torch.cuda.get_device_capability() != (10, 7):
        _expect_value_error(lambda: _call(buffer, *shuffled, 1, hidden, weight_layout='row_shuffled'),
                            'row-shuffled FP8xFP4 weights off SM107')
        dist_print('row-shuffled FP8xFP4: rejected off SM107; output check skipped (needs the SM107 packed K=64 MMA, '
                   f'this device is CC {torch.cuda.get_device_capability()})', once_in_node=True)
        buffer.destroy()
        return

    for num_tokens in (1, 16, 84, 85, 128, num_rows):
        g = torch.Generator(device='cuda').manual_seed(300 + num_tokens)
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda', generator=g)
        ids = torch.rand((num_tokens, num_experts), device='cuda', generator=g).topk(num_topk, dim=-1).indices
        weights = torch.rand((num_tokens, num_topk), device='cuda', generator=g)
        _stage(buffer, x, ids, weights)
        ref = _call(buffer, *block8, num_tokens, hidden)
        for numerics in ('default', 'trtllm'):
            _stage(buffer, x, ids, weights)
            y = _call(buffer, *shuffled, num_tokens, hidden, weight_layout='row_shuffled', numerics=numerics)
            if numerics == 'default':
                diff = calc_diff(y, ref)
                assert diff < 1e-6, f'row-shuffled != gate/up block-8 weights: {diff} at {num_tokens} tokens'
    dist_print('row-shuffled FP8xFP4 == gate/up block-8 weights (SM107)', once_in_node=True)
    buffer.destroy()


def test(local_rank: int, num_local_ranks: int):
    jit_cache = tempfile.TemporaryDirectory(prefix='deep-gemm-compact-buffer-')
    os.environ['DG_JIT_CACHE_DIR'] = jit_cache.name
    if 'MASTER_PORT' not in os.environ:
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            os.environ['MASTER_PORT'] = str(s.getsockname()[1])
    _, num_ranks, group = init_dist(local_rank, num_local_ranks)
    assert num_ranks == 1
    os.environ['DG_COMM_KERNEL_DEBUG'] = '0'
    test_compact_buffer(group)
    test_row_shuffled(group)
    dist.destroy_process_group()
    jit_cache.cleanup()


if __name__ == '__main__':
    torch.multiprocessing.spawn(test, args=(1,), nprocs=1)
