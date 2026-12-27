# Balanced M blocks (SM103 FP8xFP4 prefill tiles): an expert keeps its `ceil(rows / BLOCK_M)` blocks but spreads
# its rows evenly over them, and each block's rows are split evenly between the epilogue warpgroups.
#
# The routing gives every expert an exact row count around the block boundaries (one row past a full block, a
# block and a half, exact multiples, empty and tiny experts), and the `global_num_tokens` hint selects the tile.
# Checks, for 192- and 240-row tiles, with the tokens dealt evenly to the ranks and with uneven ranks plus masked
# top-k entries:
#   - `DG_MEGA_MOE_BALANCE_BLOCKS=0/1` only moves rows between blocks: `y` and the expert receive counts are
#     bitwise equal, and the counts match the routing
#   - the switch has teeth where it is enabled (the printed config flips), and stays off elsewhere: a 128-row
#     tile never balances
# Shared experts with balanced blocks are covered by `test_mega_moe.py` against the DeepEP baseline.
#
# Usage:
#   python3 sgl_deep_gemm/tests/test_mega_moe_balanced_blocks.py --num-processes 8
#   # Ring wrapping at full load:
#   python3 sgl_deep_gemm/tests/test_mega_moe_balanced_blocks.py --num-processes 2 --num-max-tokens-per-rank 1600
#   # Larger shape with timings:
#   python3 sgl_deep_gemm/tests/test_mega_moe_balanced_blocks.py --num-processes 8 --hidden 5120 \
#       --intermediate-hidden 2304 --num-experts 416 --num-topk 6 --num-max-tokens-per-rank 16384 --bench 30

import argparse
import os
import re
import sys
import tempfile
import torch
import torch.distributed as dist
from typing import Dict, List, Optional, Tuple

import deep_gemm
from deep_gemm.utils.dist import dist_print, init_dist

_CONFIG_LINE = re.compile(
    r'num_tokens=(\d+), global_num_tokens=(-?\d+),.*balance_expert_blocks=(true|false),.*\): MegaMoEConfig\(block_m=(\d+)')
# Rows per expert in units of (BLOCK_M, extra rows), cycled over the experts
_ROW_PATTERN = ((1, 1), (2, 0), (1, None), (0, 0), (2, 1), (0, 5), (3, 17), (1, 0), (1, -1), (1, 16), (0, 1), (2, -1))


def rows_per_expert(block_m: int, num_experts: int, num_topk: int, num_ranks: int) -> List[int]:
    rows = [b * block_m + (block_m // 2 if r is None else r) for b, r in
            (_ROW_PATTERN[i % len(_ROW_PATTERN)] for i in range(num_experts))]
    # Every rank holds the same number of tokens, each with `num_topk` distinct experts
    rows[-1] += -sum(rows) % (num_topk * num_ranks)
    assert max(rows) <= sum(rows) // num_topk, 'an expert needs more rows than there are tokens'
    return rows


def exact_routing(rows: List[int], num_topk: int) -> torch.Tensor:
    # Column-major layout: a run of one expert is shorter than the token count, so no token repeats an expert
    slots = torch.repeat_interleave(torch.arange(len(rows)), torch.tensor(rows))
    return slots.view(num_topk, -1).t().contiguous()


def find_hint(target_block_m: int, num_ranks: int, num_experts: int, num_max_tokens_per_rank: int,
              num_tokens: int, num_topk: int, mma_type: str) -> Optional[int]:
    limit = num_ranks * num_max_tokens_per_rank
    for hint in range(num_ranks, limit + 1, num_ranks):
        if deep_gemm.get_block_m_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk,
                                              mma_type, global_num_tokens=hint) == target_block_m:
            return hint
    return None


class ConfigCapture:
    """Collects `DG_PRINT_CONFIGS` lines, which the C++ heuristic writes to fd 1 once per key."""

    def __init__(self):
        self.configs: Dict[Tuple[int, int, bool], int] = {}

    def run(self, fn):
        sys.stdout.flush()
        saved = os.dup(1)
        with tempfile.TemporaryFile(mode='w+') as f:
            os.dup2(f.fileno(), 1)
            try:
                result = fn()
                torch.cuda.synchronize()
            finally:
                os.dup2(saved, 1)
                os.close(saved)
            f.seek(0)
            for match in _CONFIG_LINE.finditer(f.read()):
                self.configs[(int(match.group(1)), int(match.group(2)), match.group(3) == 'true')] = int(match.group(4))
        return result


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    os.environ['DG_PRINT_CONFIGS'] = '1'
    hidden, inter = args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_local_experts = num_experts // num_ranks
    num_max_tokens_per_rank = args.num_max_tokens_per_rank
    mma_type = 'fp8xfp4'
    sf_layout = deep_gemm.transform_sf_into_required_layout

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, inter, mma_type=mma_type)

    # Packed E2M1 expert weights with unit UE8M0 SFs
    generator = torch.Generator(device='cuda').manual_seed(rank_idx)
    def packed_fp4(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w = torch.randint(0, 120, (num_local_experts, n, k // 2), dtype=torch.uint8, device='cuda', generator=generator)
        sf = torch.full((num_local_experts, n, k // 32), 0.015625, device='cuda')
        return w.view(torch.int8), sf_layout(sf, n, k, (1, 32), num_local_experts)
    l1_weights, l2_weights = deep_gemm.transform_weights_for_mega_moe(
        packed_fp4(inter * 2, hidden), packed_fp4(hidden, inter), 'swiglu', mma_type)

    capture = ConfigCapture()
    dist_print(f'Config: {num_ranks} ranks x {num_local_experts} local experts, top-{num_topk}, '
               f'hidden={hidden}, inter={inter}, {num_max_tokens_per_rank} max tokens/rank', once_in_node=True)

    for block_m, layout in ((int(v), w) for v in args.block_ms.split(',') for w in ('even', 'uneven')):
        rows = rows_per_expert(block_m, num_experts, num_topk, num_ranks)
        routing = exact_routing(rows, num_topk)
        if layout == 'even':
            # Tokens are dealt to the ranks round-robin, so every expert receives rows from every rank
            topk_idx = routing[rank_idx::num_ranks]
        else:
            # Rank `r` holds a share of `r + 1`, and a tenth of the selections are masked
            mask = torch.rand(routing.shape, generator=torch.Generator().manual_seed(block_m), device='cpu') < 0.1
            routing = routing.cpu().masked_fill(mask, -1)
            rows = torch.bincount(routing[routing >= 0], minlength=num_experts).tolist()
            bounds = [routing.size(0) * (r * (r + 1) // 2) // (num_ranks * (num_ranks + 1) // 2)
                      for r in range(num_ranks + 1)]
            topk_idx = routing[bounds[rank_idx]:bounds[rank_idx + 1]]
        topk_idx = topk_idx.to(torch.int32).cuda()
        num_tokens = topk_idx.size(0)
        assert 0 < num_tokens <= num_max_tokens_per_rank, \
            f'{num_tokens} tokens per rank exceed --num-max-tokens-per-rank {num_max_tokens_per_rank}'
        tag = f'BLOCK_M {block_m}, {layout}'
        hint = find_hint(block_m, num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type)
        if hint is None:
            dist_print(f' > [{tag}] no `global_num_tokens` selects this tile here, skipped',
                       once_in_node=True)
            continue

        torch.manual_seed(1000 + rank_idx)
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
        topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float, device='cuda')

        def run(balance: int, recv_stats: Optional[torch.Tensor]) -> torch.Tensor:
            os.environ['DG_MEGA_MOE_BALANCE_BLOCKS'] = str(balance)
            try:
                deep_gemm.mega_moe_pre_dispatch(
                    x, topk_idx, topk_weights, buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                    num_tokens, 32, mma_type)
                y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
                deep_gemm.fp8_fp4_mega_moe(
                    y, l1_weights, l2_weights, buffer,
                    cumulative_local_expert_recv_stats=recv_stats, recipe=(1, 1, 32),
                    fast_math=bool(args.fast_math), global_num_tokens=hint)
            finally:
                os.environ.pop('DG_MEGA_MOE_BALANCE_BLOCKS', None)
            return y

        def run_and_check(balance: int) -> Tuple[torch.Tensor, torch.Tensor, set]:
            stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            dist.barrier()
            y = capture.run(lambda: run(balance, stats))
            dist.barrier()
            flags = {b for (t, h, b), v in capture.configs.items() if (t, h) == (num_tokens, hint)}
            tiles = {v for (t, h, b), v in capture.configs.items() if (t, h) == (num_tokens, hint)}
            assert tiles == {block_m}, f'[{tag}] rank {rank_idx}: kernel BLOCK_M {tiles} (hint={hint})'
            return y, stats, flags

        y_full, stats_full, flags = run_and_check(0)
        assert flags == {False}, f'[{tag}] DG_MEGA_MOE_BALANCE_BLOCKS=0 left the balancing on'
        y_balanced, stats_balanced, flags = run_and_check(1)
        assert torch.isfinite(y_full).all(), 'non-finite output'
        assert torch.equal(y_full, y_balanced), \
            f'[{tag}] rank {rank_idx}: balanced M blocks changed the output, max |delta| ' \
            f'{(y_full.float() - y_balanced.float()).abs().max().item():.3e}'
        assert torch.equal(stats_full, stats_balanced), f'[{tag}] rank {rank_idx}: receive counts differ'
        expected = torch.tensor(rows[rank_idx * num_local_experts:(rank_idx + 1) * num_local_experts],
                                dtype=torch.int, device='cuda')
        assert torch.equal(stats_balanced, expected), \
            f'[{tag}] rank {rank_idx}: received {stats_balanced.tolist()}, routed {expected.tolist()}'
        is_balanced = True in flags
        assert block_m >= 192 or not is_balanced, f'[{tag}] a {block_m}-row tile must not balance its blocks'
        counts = [None] * num_ranks
        dist.all_gather_object(counts, num_tokens, group=group)
        dist_print(f' > [{tag}] tokens/rank {counts}, {min(rows)}-{max(rows)} rows/expert: bitwise equal, '
                   f'balancing {"on" if is_balanced else "off"}', once_in_node=True)

        if args.bench and is_balanced:
            for balance in (0, 1):
                for _ in range(5):
                    run(balance, None)
            times = {0: [], 1: []}
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(args.bench):
                # Alternate arms so clock or thermal drift affects both equally.
                for balance in (0, 1):
                    run(balance, None)
                    dist.barrier()
                    torch.cuda.synchronize()
                    os.environ['DG_MEGA_MOE_BALANCE_BLOCKS'] = str(balance)
                    start.record()
                    deep_gemm.fp8_fp4_mega_moe(
                        torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda'),
                        l1_weights, l2_weights, buffer,
                        recipe=(1, 1, 32), fast_math=bool(args.fast_math), global_num_tokens=hint)
                    end.record()
                    torch.cuda.synchronize()
                    os.environ.pop('DG_MEGA_MOE_BALANCE_BLOCKS', None)
                    times[balance].append(start.elapsed_time(end) * 1e3)
            medians = torch.tensor([sorted(t)[len(t) // 2] for t in times.values()], device='cuda')
            all_medians = [torch.empty_like(medians) for _ in range(num_ranks)]
            dist.all_gather(all_medians, medians, group=group)
            t_full, t_balanced = torch.stack(all_medians).max(dim=0).values.tolist()
            dist_print(f'   bench [{tag}] slowest rank, median us: {t_full:.1f} -> {t_balanced:.1f} '
                       f'({t_balanced / t_full - 1:+.1%})', once_in_node=True)

    dist_print('OK', once_in_node=True)
    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=2)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=4096)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--intermediate-hidden', type=int, default=512)
    parser.add_argument('--num-experts', type=int, default=32)
    parser.add_argument('--num-topk', type=int, default=4)
    parser.add_argument('--fast-math', type=int, default=1)
    parser.add_argument('--block-ms', type=str, default='128,192,240', help='tiles to cover')
    parser.add_argument('--bench', type=int, default=0, help='time each arm N times')
    args = parser.parse_args()
    assert args.num_experts % args.num_processes == 0
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
    sys.exit(0)
