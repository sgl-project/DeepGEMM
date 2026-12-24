# Check NVFP4 TRT-layout bitwise equality and benchmark both layouts.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29532 \
#       python3 sgl_deep_gemm/tests/test_mega_moe_nvfp4_trtllm.py --bench 60

import argparse
import os
import sys
import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
from typing import Tuple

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


def jit_specializations(cache_dir):
    configs = set()
    for path in Path(cache_dir).glob('cache/sm100_fp8_fp4_mega_moe.*/kernel.cu'):
        template = path.read_text().split('reinterpret_cast<void*>(&', 1)[1].split('<', 1)[1].split('>);', 1)[0]
        configs.add(tuple(value.strip() for value in template.split(',')))
    return configs


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    if args.check_pairs:
        assert torch.cuda.get_device_capability() == (10, 3)
        cache = tempfile.TemporaryDirectory()
        os.environ.update(DG_JIT_CACHE_DIR=cache.name, DG_MEGA_MOE_EXPERT_TILES='0')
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
    if args.check_pairs:
        limit = min(num_experts, num_global_experts - num_topk)
        start = 0
        for count in (512, 320, 448, 193, 321, 65, 129, 192, 1025, 511, 513, 255, 383, 257, 128, 64, 127, 16):
            if len(hot_counts) == limit:
                break
            if count > num_tokens or start + count > num_tokens * num_topk:
                continue
            expert = len(hot_counts)
            scores[:, expert] = -torch.inf
            scores[torch.arange(start, start + count, device='cuda') % num_tokens, expert] = 20
            start += count
            hot_counts.append(count)
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    if hot_counts:
        assert torch.bincount(topk_idx.flatten())[:len(hot_counts)].tolist() == hot_counts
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
    options = dict(recipe=(1, 1, GRAN_K), activation=activation, fast_math=bool(args.fast_math))
    if args.oai_scales:
        buffer.x_scales[:num_tokens].uniform_(0.75, 1.25)
        options.update(activation_clamp=7.0, use_x_scales=True,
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
            weight_layout=layout, **options)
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
        def check_bitwise(reference, repeats):
            os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '1'
            for _ in range(repeats):
                result = run(arms['trtllm'], 'trtllm')
                assert torch.equal(result.view(torch.int16), reference.view(torch.int16)), 'BF16 bit mismatch'
            os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '0'

        single = jit_specializations(cache.name)
        assert single and all(params[-1] == 'false' for params in single)
        check_bitwise(y_trt, 5)
        added = jit_specializations(cache.name) - single
        if os.getenv('DG_MEGA_MOE_TILES'):
            assert not added, 'explicit tiles must retain the single-task kernel'
            dist_print(' > explicit tiles retain single tasks, bitwise', once_in_node=True)
        else:
            assert len(added) == 1, f'expected one expert-tile specialization, got {len(added)}'
            params, = added
            assert params[-1] == 'true' and tuple(map(int, params[6:12])) == (256, 128, 256, 32, 16, 256), params
            ring_tokens, sf_ring_tokens, stages = map(int, params[14:17])
            assert ring_tokens % 64 == 0 and ring_tokens // 64 * 256 <= sf_ring_tokens, params
            assert stages == 5 and int(params[20]) == 256, params
            dist_print(' > expert tiles match single tasks bitwise', once_in_node=True)
        if args.oai_scales:
            saved_weights = topk_weights
            factors = topk_weights.new_tensor([0.0, 2.0 ** -18, 2.0 ** -10, 1.0, 2.0 ** 14])
            rows = torch.arange(num_tokens, device=topk_weights.device) % factors.numel()
            topk_weights = saved_weights * factors[rows, None]
            reference = run(arms['trtllm'], 'trtllm')
            assert torch.isfinite(reference).all() and torch.count_nonzero(reference[rows == 0]) == 0
            check_bitwise(reference, 1)
            topk_weights = saved_weights
            dist_print(' > NVFP4 scale extremes match single tasks bitwise', once_in_node=True)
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
        if args.check_pairs and not os.getenv('DG_MEGA_MOE_TILES'):
            order.insert(2, ('trtllm-expert', 'trtllm', arms['trtllm']))
        if args.aa:
            # A/A control for allocation-placement effects.
            order.append(('megamoe#2', 'megamoe',
                          ((mm_l1.clone(), mm_l1_sf.clone()), (mm_l2.clone(), mm_l2_sf.clone()))))
        for label, layout, weights in order:
            if args.check_pairs:
                os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '1' if label == 'trtllm-expert' else '0'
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
                    weight_layout=layout, **options)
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
        os.environ['DG_MEGA_MOE_EXPERT_TILES'] = '0'
        cache.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192)
    parser.add_argument('--num-tokens', type=int, default=2048)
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
    parser.add_argument('--check-pairs', action='store_true', help='check SM103 expert tiles against single tasks')
    parser.add_argument('--oai-scales', action='store_true', help='use clamped SwiGLU-OAI with input and expert scales')
    args = parser.parse_args()
    if args.hidden is None:
        args.hidden = 7168 if args.check_pairs else 4096
    if args.intermediate_hidden is None:
        args.intermediate_hidden = 5120 if args.check_pairs else 4096
    if args.check_pairs and (args.hidden, args.intermediate_hidden) != (7168, 5120):
        parser.error('expert tiles require --hidden 7168 --intermediate-hidden 5120')
    assert args.num_tokens <= args.num_max_tokens_per_rank
    torch.multiprocessing.spawn(test, args=(1, args), nprocs=1)
    sys.exit(0)
