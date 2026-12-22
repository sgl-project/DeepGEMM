# Check NVFP4 TRT-layout bitwise equality and benchmark both layouts.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29532 \
#       python3 sgl_deep_gemm/tests/test_mega_moe_nvfp4_trtllm.py --bench 60

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_nvfp4, transform_ue4m3_sf_into_required_layout
from deep_gemm.utils.dist import dist_print, init_dist

GRAN_K = 16


def cast_weights(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    num_groups, n, k = w.shape
    packed = torch.empty((num_groups, n, k // 2), device='cuda', dtype=torch.int8)
    sf = torch.empty((num_groups, n, k // GRAN_K), device='cuda', dtype=torch.float)
    for i in range(num_groups):
        packed[i], sf[i] = per_token_cast_to_nvfp4(w[i], gran_k=GRAN_K)
    return packed, transform_ue4m3_sf_into_required_layout(sf, n)


def l1_to_trtllm(w: torch.Tensor) -> torch.Tensor:
    """Swap the two 8-row halves of every 16-row L1 group (`row ^ 8`)."""
    e, n, k = w.shape
    return w.view(e, n // 16, 2, 8, k).flip(2).reshape(e, n, k).contiguous()


def l2_to_trtllm(w: torch.Tensor) -> torch.Tensor:
    """TRT-LLM transposes each 32-row L2 group 8x4 -> 4x8."""
    e, n, k = w.shape
    return w.view(e, n // 32, 8, 4, k).transpose(2, 3).reshape(e, n, k).contiguous()


def swap_l1_sf_halves(sf: torch.Tensor) -> torch.Tensor:
    """After UTCCP packing, the L1 row swap `row ^ 8` becomes `slot ^ 32`."""
    e, mn, k = sf.shape
    return torch.empty_like(sf).copy_(sf.reshape(e, mn // 64, 2, 32, k).flip(2).reshape(e, mn, k))


def sf_to_trtllm(sf: torch.Tensor, is_l1: bool) -> torch.Tensor:
    """Pack SFs as [row block][k chunk][128 words].

    L2 maps SMEM slot i0 + 4*i1 + 16*i2 to GMEM word i0 + 32*i1 + 4*i2.
    """
    e, mn, k_words = sf.shape
    src = sf.reshape(e, mn // 128, 128, k_words)
    if is_l1:
        gmem_of_slot = torch.arange(128, device=sf.device)
    else:
        s_idx = torch.arange(128, device=sf.device)
        gmem_of_slot = (s_idx % 4) + 32 * ((s_idx // 4) % 4) + 4 * (s_idx // 16)
    out = torch.empty((e, mn // 128, k_words, 128), dtype=sf.dtype, device=sf.device)
    out[:, :, :, gmem_of_slot] = src.permute(0, 1, 3, 2)
    # Preserve the logical shape expected by host validation.
    return out.reshape(e, mn, k_words)


def localize_rows_if_aligned(t: torch.Tensor) -> torch.Tensor:
    """Tensors whose row halves are not whole allocation granules stay in plain memory."""
    num_half_bytes = t[0].nbytes // deep_gemm.get_num_locality_domains()
    return deep_gemm.localize_rows(t) if num_half_bytes % deep_gemm.locality_domain.get_granularity() == 0 else t


def layout_of(arm: str) -> str:
    return arm.split('#')[0].split('-')[0]


def jit_sources(cache_dir):
    return {path.read_text() for path in Path(cache_dir).glob('cache/sm100_fp8_fp4_mega_moe.*/kernel.cu')}


def check_expert_specialization(added):
    assert len(added) == 1, f'expected one new expert-tile JIT specialization, got {len(added)}'
    source, = added
    template = source.split('reinterpret_cast<void*>(&', 1)[1].split('<', 1)[1].split('>);', 1)[0]
    params = [value.strip() for value in template.split(',')]
    block_m, block_n, block_k, store_l1, store_l2 = map(int, params[6:11])
    sf_block_m = int(params[11])
    ring_tokens, sf_ring_tokens, stages = map(int, params[14:17])
    assert (block_m, block_n, block_k, store_l1, store_l2) == (256, 128, 256, 32, 16), source
    assert sf_block_m == 256 and ring_tokens % 64 == 0 and ring_tokens // 64 * sf_block_m <= sf_ring_tokens, source
    assert stages == 5 and int(params[20]) == 256, source
    assert params[-2:] == ['true', 'true'], source


def check_pack_bits(weights):
    plain, scales = weights
    patterns = torch.tensor([0, -1, -(1 << 63), 0x7ff0000000000001, 0x7ff8123456789abc],
                            dtype=torch.int64, device=plain.device)
    words = plain[0].numel() // 8
    storage = patterns.repeat(words // patterns.numel() + 2)
    for offset in (0, 1):
        raw = storage[offset:offset + words].view(torch.int8).view_as(plain[:1])
        packed, _ = deep_gemm.tile_trtllm_nvfp4((raw, scales[:1]))
        assert torch.equal(packed.transpose(2, 3).reshape_as(raw), raw)


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    if args.check_pairs:
        cache = tempfile.TemporaryDirectory()
        os.environ['DG_JIT_CACHE_DIR'] = cache.name
        os.environ['DG_MEGA_MOE_PAIR_TASKS'] = '0'
        os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '0'
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    assert num_ranks == 1, 'one rank stands in for one EP rank of a larger MoE'
    torch.manual_seed(0)

    num_tokens, hidden, inter = args.num_tokens, args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_global_experts = max(args.num_global_experts, num_experts)

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    x_packed, x_sf = per_token_cast_to_nvfp4(x, gran_k=GRAN_K, use_packed_ue4m3=True)
    scores = torch.randn((num_tokens, num_global_experts), dtype=torch.float, device='cuda')
    hot_counts = []
    if args.check_pairs and num_tokens >= 512 and num_experts >= 4 and 4 <= num_topk <= num_global_experts - 4:
        hot_counts = [512, 256, 193, 255] if num_tokens < 1024 else [1024, 512, 193, 255]
        if num_tokens == 3072 and num_experts >= 28 and num_global_experts >= num_topk + 28:
            hot_counts = [8] * 8 + [3061, 1277] + [448] * 17 + [270]
        elif num_tokens == 736 and num_experts >= 15 and num_global_experts >= num_topk + 15:
            hot_counts = [192] * 13 + [321, 127]
        elif num_tokens in (928, 944) and num_experts >= 28 and num_global_experts >= num_topk + 28:
            hot_counts = [128] * 25 + [193, 193, 126] if num_tokens == 928 else [192] * 13 + [321, 127] + [64] * 13
        elif num_tokens >= 1120 and num_experts >= 14 and num_global_experts >= num_topk + 14:
            hot_counts = [1025, 512, 193, 255, 65, 127, 320, 448, 511, 513, 64, 64, 128, 255]
            if num_tokens >= 1152 and num_experts >= 15 and num_global_experts >= num_topk + 15:
                hot_counts.append(128)
        elif num_tokens >= 1024 and num_experts >= 10 and num_global_experts >= num_topk + 10:
            hot_counts.extend([65, 127, 320, 448, 511, 513])
        elif num_tokens < 1024 and num_experts >= 6 and num_global_experts >= num_topk + 6:
            hot_counts.extend([321, 383])
            if num_tokens >= 704 and num_experts >= 9 and num_global_experts >= num_topk + 9:
                hot_counts.extend([257, 288, 319])
        assert sum(hot_counts) <= num_tokens * num_topk
        scores[:, :len(hot_counts)] = -torch.inf
        start = 0
        for expert, count in enumerate(hot_counts):
            scores[torch.arange(start, start + count, device='cuda') % num_tokens, expert] = 20
            start += count
    elif args.check_pairs:
        scores[:num_tokens // 2, 0] += 20
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    # Simulate one rank's expert slice.
    topk_idx = torch.where(topk_idx < num_experts, topk_idx, torch.full_like(topk_idx, -1)).long()
    topk_weights = topk_weights.masked_fill(topk_idx < 0, 0)
    num_pool_rows = int((topk_idx >= 0).sum())

    l1 = torch.randn((num_experts, inter * 2, hidden), dtype=torch.bfloat16, device='cuda')
    l2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device='cuda')
    l1_packed, l1_raw_sf = cast_weights(l1)
    l2_packed, l2_raw_sf = cast_weights(l2)

    activation = 'swigluoai' if args.oai_scales else 'swiglu'
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, args.num_max_tokens_per_rank, num_topk,
        hidden, inter, mma_type='nvfp4xnvfp4', activation=activation)
    options = {}
    if args.oai_scales:
        buffer.x_scales[:num_tokens].uniform_(0.75, 1.25)
        options = dict(activation_clamp=7.0, use_x_scales=True,
                       l1_alphas=torch.empty(num_experts, 2, device='cuda').uniform_(0.004, 0.019),
                       l2_alphas=torch.empty(num_experts, device='cuda').uniform_(0.01, 0.03),
                       l2_act_scales=torch.empty(num_experts, device='cuda').uniform_(0.75, 1.25))

    (mm_l1, mm_l1_sf), (mm_l2, mm_l2_sf) = deep_gemm.transform_weights_for_mega_moe(
        (l1_packed, l1_raw_sf), (l2_packed, l2_raw_sf), activation, 'nvfp4xnvfp4')
    trt_l1, trt_l2 = l1_to_trtllm(mm_l1), l2_to_trtllm(mm_l2)
    trt_l1_sf = sf_to_trtllm(swap_l1_sf_halves(mm_l1_sf), True)
    trt_l2_sf = sf_to_trtllm(mm_l2_sf, False)
    arms = {
        'megamoe': ((mm_l1, mm_l1_sf), (mm_l2, mm_l2_sf)),
        'trtllm': ((trt_l1, trt_l1_sf), (trt_l2, trt_l2_sf)),
    }
    if deep_gemm.is_localization_available():
        arms['trtllm-local'] = tuple((localize_rows_if_aligned(w), localize_rows_if_aligned(sf))
                                     for w, sf in arms['trtllm'])
        assert all(not deep_gemm.is_localized(w) for w, _ in arms['trtllm-local'])

    def run(weights, layout: str) -> torch.Tensor:
        buffer.x[:num_tokens].copy_(x_packed)
        buffer.x_sf[:num_tokens].copy_(x_sf)
        buffer.topk_idx[:num_tokens].copy_(topk_idx)
        buffer.topk_weights[:num_tokens].copy_(topk_weights)
        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_fp4_mega_moe(
            y=y, l1_weights=weights[0], l2_weights=weights[1], sym_buffer=buffer,
            recipe=(1, 1, GRAN_K), activation=activation,
            fast_math=bool(args.fast_math), weight_layout=layout, **options)
        torch.cuda.synchronize()
        return y

    dist_print(f'Config: {num_tokens} tokens, hidden={hidden}, inter={inter}, '
               f'{num_topk}/{num_global_experts} experts, {num_experts} local, '
               f'pool {num_pool_rows} rows', once_in_node=True)

    # Reject weight and scale views incompatible with the dense tensor maps.
    for layer, (w, sf) in enumerate(arms['trtllm']):
        # Gaps between experts: each matrix is dense, but `[E * N, K]` flattening would read the gaps
        backing = torch.zeros((2 * w.size(0), *w.shape[1:]), dtype=w.dtype, device=w.device)
        backing[::2] = w
        strided_sf = sf[..., :1].contiguous().expand_as(sf)
        for strided, what in ((backing[::2], 'weights'), (strided_sf, 'scales')):
            assert not strided.is_contiguous()
            weights = list(arms['trtllm'])
            weights[layer] = (strided, sf) if what == 'weights' else (w, strided)
            try:
                run(weights, 'trtllm')
            except RuntimeError as error:
                assert 'is_contiguous' in str(error), str(error)
            else:
                raise AssertionError(f'L{layer + 1} accepted non-contiguous TRT {what}')

    y_mm = run(arms['megamoe'], 'megamoe')
    y_trt = run(arms['trtllm'], 'trtllm')
    assert y_mm.abs().sum() > 0, 'megamoe arm produced an all-zero output'
    assert torch.equal(y_trt, y_mm), (
        'trtllm layout differs from megamoe layout: '
        f'max |delta| {(y_trt.float() - y_mm.float()).abs().max().item():.3e}')
    dist_print(' > trtllm weights + scales == megamoe layout, bitwise', once_in_node=True)
    if args.check_pairs:
        assert torch.cuda.get_device_capability() == (10, 3)
        block_m = deep_gemm.get_block_m_for_mega_moe(
            1, num_experts, buffer.num_max_tokens_per_rank, num_tokens, num_topk, buffer.mma_type)
        supports_fixed_pairs = block_m in (64, 128)
        counts = torch.bincount(topk_idx[topk_idx >= 0], minlength=num_experts)
        if hot_counts:
            assert counts[:len(hot_counts)].tolist() == hot_counts
            dist_print(f' > Routed rows for first experts: {hot_counts}', once_in_node=True)
        if supports_fixed_pairs:
            blocks = (counts + block_m - 1) // block_m
            assert (blocks >= 2).any() and (blocks % 2 == 1).any(), 'need both shared weights and unpaired tails'

        single_sources = jit_sources(cache.name)
        os.environ['DG_MEGA_MOE_PAIR_TASKS'] = '1'
        for _ in range(5):
            paired = run(arms['trtllm'], 'trtllm')
            assert torch.equal(paired.view(torch.int16), y_trt.view(torch.int16))
        new_sources = jit_sources(cache.name) - single_sources
        if supports_fixed_pairs:
            assert len(new_sources) == 1, 'expected a new paired JIT specialization'
            single, changes = re.subn(r', true(, false\s*>\);)', r', false\1', new_sources.pop())
            assert changes == 1 and single in single_sources, 'pairing must be the only template change'
            dist_print(f' > BM{block_m} paired and single tasks match bitwise', once_in_node=True)
        else:
            assert not new_sources, 'unsupported fixed tiles must retain the single-task kernel'
            dist_print(f' > BM{block_m} retains the single-task kernel', once_in_node=True)
        os.environ['DG_MEGA_MOE_PAIR_TASKS'] = '0'
        if not os.getenv('DG_MEGA_MOE_TILES'):
            previous = jit_sources(cache.name)
            os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '1'
            for _ in range(5):
                expert_output = run(arms['trtllm'], 'trtllm')
                assert torch.equal(expert_output.view(torch.int16), y_trt.view(torch.int16))
            os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '0'
            check_expert_specialization(jit_sources(cache.name) - previous)
            check_pack_bits(arms['trtllm'][0])
            tiled = tuple(map(deep_gemm.tile_trtllm_nvfp4, arms['trtllm']))
            canonical = ((l1_packed, l1_raw_sf), (l2_packed, l2_raw_sf))
            direct = tuple(deep_gemm.tile_trtllm_nvfp4(pair, source_layout='canonical') for pair in canonical)
            for (data, factors), (expected, expected_factors) in zip(direct, tiled):
                assert data.is_contiguous() and torch.equal(data, expected)
                assert factors.is_contiguous() and torch.equal(factors, expected_factors)
            for pair, source in ((canonical[0], 'trtllm'), (arms['trtllm'][1], 'canonical'), (canonical[1], 'unknown')):
                try:
                    deep_gemm.tile_trtllm_nvfp4(pair, source_layout=source)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f'accepted invalid source for {source}')
            for (blocked, scales), (plain, original_scales) in zip(tiled, arms['trtllm']):
                assert scales is original_scales and blocked.is_contiguous()
                assert blocked.shape == (num_experts, plain.size(1) // 256, plain.size(2) // 128, 256, 128)
                assert torch.equal(blocked.transpose(2, 3).reshape_as(plain), plain)
                for invalid in ((blocked, scales), (plain, scales[..., :-1]), (plain.view(torch.uint8), scales)):
                    try:
                        deep_gemm.tile_trtllm_nvfp4(invalid)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('accepted invalid input for TRT-LLM packing')

            def reject_layout(weights, layout='trtllm_tile256'):
                try:
                    run(weights, layout)
                except RuntimeError as error:
                    assert 'assert' in str(error).lower(), str(error)
                else:
                    raise AssertionError(f'accepted invalid weights for {layout}')

            previous = jit_sources(cache.name)
            reject_layout(tiled)
            os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '1'
            reject_layout(tiled, 'trtllm')
            reject_layout(arms['trtllm'])
            reject_layout((tiled[0], arms['trtllm'][1]))
            reject_layout(((tiled[0][0].transpose(2, 3), tiled[0][1]), tiled[1]))
            reject_layout(((tiled[0][0].flatten(1, 2).unflatten(1, (28, 40)), tiled[0][1]), tiled[1]))
            os.environ['DG_MEGA_MOE_TILES'] = '2,128,32,32,128,2'
            reject_layout(tiled)
            os.environ.pop('DG_MEGA_MOE_TILES')
            assert jit_sources(cache.name) == previous
            for _ in range(5):
                result = run(tiled, 'trtllm_tile256')
                assert torch.equal(result.view(torch.int16), y_trt.view(torch.int16))
            added = jit_sources(cache.name) - previous
            check_expert_specialization(added)
            assert 'RowShuffledTile256' in next(iter(added))
            result = run(direct, 'trtllm_tile256')
            assert torch.equal(result.view(torch.int16), y_trt.view(torch.int16))
            assert jit_sources(cache.name) - previous == added
            del direct
            os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '0'
            dist_print(' > tiled TRT-LLM weights match single tasks bitwise', once_in_node=True)
            if args.oai_scales:
                saved_weights = topk_weights
                factors = topk_weights.new_tensor([0.0, 2.0 ** -18, 2.0 ** -10, 1.0, 2.0 ** 14])
                rows = torch.arange(num_tokens, device=topk_weights.device) % factors.numel()
                topk_weights = saved_weights * factors[rows, None]
                reference = run(arms['trtllm'], 'trtllm')
                os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '1'
                scaled = run(arms['trtllm'], 'trtllm')
                tiled_scaled = run(tiled, 'trtllm_tile256')
                os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '0'
                topk_weights = saved_weights
                assert torch.isfinite(reference).all() and torch.count_nonzero(reference[rows == 0]) == 0
                assert torch.equal(scaled.view(torch.int16), reference.view(torch.int16))
                assert torch.equal(tiled_scaled.view(torch.int16), reference.view(torch.int16))
                dist_print(' > NVFP4 scale extremes match single tasks bitwise', once_in_node=True)
            dist_print(' > BM256 expert tiles (5/6, 7/7 or 9/9 stages, 2 banks, 32/16 stores, 64-row pages) '
                       'match single tasks bitwise', once_in_node=True)
    if 'trtllm-local' in arms:
        assert torch.equal(run(arms['trtllm-local'], 'trtllm'), y_mm), 'row-localized trtllm weights differ from megamoe layout'
        localized = [t is not plain for local, trt in zip(arms['trtllm-local'], arms['trtllm']) for t, plain in zip(local, trt)]
        dist_print(f' > row-localized trtllm (L1 w/sf, L2 w/sf localized: {localized}) == megamoe layout, bitwise', once_in_node=True)

    # Incorrect weights or scale packing must change the output.
    assert not torch.equal(run(((mm_l1, trt_l1_sf), arms['trtllm'][1]), 'trtllm'), y_mm), \
        'unshuffled L1 weights also matched -- the weight check has no teeth'
    dist_print(' > weight control: unshuffled L1 diverges', once_in_node=True)
    assert not torch.equal(run(((trt_l1, mm_l1_sf.contiguous()), (trt_l2, mm_l2_sf.contiguous())), 'trtllm'), y_mm), \
        'incorrect SF packing also matched -- the SF check has no teeth'
    dist_print(' > sf control: incorrect SF packing read as TRT diverges', once_in_node=True)

    if args.bench:
        order = [(name, layout_of(name), w) for name, w in arms.items()]
        if args.check_pairs:
            if supports_fixed_pairs:
                order.insert(2, ('trtllm-paired', 'trtllm', arms['trtllm']))
            if not os.getenv('DG_MEGA_MOE_TILES'):
                order.insert(3, ('trtllm-expert', 'trtllm', arms['trtllm']))
                order.insert(4, ('trtllm-tiled', 'trtllm_tile256', tiled))
        if args.aa:
            # A/A control for allocation-placement effects.
            order.append(('megamoe#2', 'megamoe',
                          ((mm_l1.clone(), mm_l1_sf.clone()), (mm_l2.clone(), mm_l2_sf.clone()))))
        for label, layout, weights in order:
            if args.check_pairs:
                os.environ['DG_MEGA_MOE_PAIR_TASKS'] = '1' if label == 'trtllm-paired' else '0'
                os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '1' if label in ('trtllm-expert', 'trtllm-tiled') else '0'
            for _ in range(5):
                run(weights, layout)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
            buffer.x[:num_tokens].copy_(x_packed)
            buffer.x_sf[:num_tokens].copy_(x_sf)
            buffer.topk_idx[:num_tokens].copy_(topk_idx)
            buffer.topk_weights[:num_tokens].copy_(topk_weights)
            times = []
            for _ in range(args.bench):
                start.record()
                deep_gemm.fp8_fp4_mega_moe(
                    y=y, l1_weights=weights[0], l2_weights=weights[1], sym_buffer=buffer,
                    recipe=(1, 1, GRAN_K), activation=activation,
                    fast_math=bool(args.fast_math), weight_layout=layout, **options)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end) * 1e3)
            times.sort()
            dist_print(f' > bench {label:10s}: median {times[len(times) // 2]:.1f} us, '
                       f'min {times[0]:.1f}, p90 {times[int(len(times) * 0.9)]:.1f} (n={len(times)})',
                       once_in_node=True)

    dist_print('OK', once_in_node=True)
    buffer.destroy()
    dist.destroy_process_group()
    if args.check_pairs:
        os.environ['DG_MEGA_MOE_PAIR_TASKS'] = '0'
        os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '0'
        cache.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192)
    parser.add_argument('--num-tokens', type=int)
    parser.add_argument('--hidden', type=int)
    parser.add_argument('--intermediate-hidden', type=int)
    parser.add_argument('--num-experts', type=int, default=64, help='local experts on this rank')
    parser.add_argument('--num-global-experts', type=int, default=256)
    parser.add_argument('--num-topk', type=int, default=8)
    parser.add_argument('--fast-math', type=int, default=1)
    parser.add_argument('--aa', action='store_true',
                        help='also bench a second canonical clone as an A/A control')
    parser.add_argument('--bench', type=int, default=0,
                        help='time the mega kernel N times per weight layout')
    parser.add_argument('--check-pairs', action='store_true', help='check SM103 paired scheduling against single tasks')
    parser.add_argument('--oai-scales', action='store_true', help='use clamped SwiGLU-OAI with input and expert scales')
    args = parser.parse_args()
    if args.num_tokens is None:
        args.num_tokens = 704 if args.check_pairs else 2048
    if args.hidden is None:
        args.hidden = 7168 if args.check_pairs else 4096
    if args.intermediate_hidden is None:
        args.intermediate_hidden = 5120 if args.check_pairs else 4096
    if args.check_pairs and (args.hidden, args.intermediate_hidden) != (7168, 5120):
        parser.error('pairing requires --hidden 7168 --intermediate-hidden 5120')
    assert args.num_tokens <= args.num_max_tokens_per_rank
    torch.multiprocessing.spawn(test, args=(1, args), nprocs=1)
    sys.exit(0)
