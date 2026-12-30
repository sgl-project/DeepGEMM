# SM103 FP8 x FP4 decode optimization next to shared experts:
#   `shared_l2_last` (`MegaMoEConfig::shared_l2_last`): on 16-row decode tiles (<= 16 tokens), shared-expert L2 tasks
#   are claimed after the routed tasks. Verified bitwise equal against a masked-row (>= 300 rows) general reference.

import argparse
from dataclasses import dataclass
import os
import re
import sys
import tempfile
import torch
import torch.distributed as dist
from typing import Dict, Optional, Set, Tuple

import deep_gemm
from deep_gemm.utils.dist import dist_print, init_dist


@dataclass(frozen=True)
class PrintedConfig:
    shared_l2_last: bool
    block_m: int
    store_block_m_l1: int
    num_split_act_stages: int
    shared_sentinel: bool
    use_shared_sentinel: bool
    early_dispatch: bool


_CONFIG_LINE = re.compile(
    r'shared_l2_last=(true|false),.*?\): MegaMoEConfig\(block_m=(\d+),.*?store_block_m_l1=(\d+),'
    r'.*?num_split_act_stages=(\d+), shared_sentinel=(\d), use_shared_sentinel=(\d),'
    r' early_dispatch=(\d),')
_ROUTINGS = ('uniform', 'masked', 'local', 'hot')
_BASELINE_TILE_OVERRIDES = {
    'DG_MEGA_MOE_TILES': '2,64,32,32,128,2',
    'DG_MEGA_MOE_SIMT_PULL': '0',
}

def make_routing(routing: str, num_tokens: int, num_experts: int, num_topk: int,
                 rank_idx: int, num_ranks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    num_local_experts = num_experts // num_ranks
    scores = torch.rand((num_tokens, num_experts), device='cuda')
    if routing == 'local':
        scores[:, :rank_idx * num_local_experts] = -1
        scores[:, (rank_idx + 1) * num_local_experts:] = -1
    elif routing == 'hot':
        scores = torch.arange(num_experts, device='cuda').flip(0).float().expand(num_tokens, -1).clone()
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_idx = topk_idx.to(torch.int32)
    topk_weights = topk_weights.float()
    if num_tokens > 0:
        # Exercise negative top-k weights (bit 31 = 1 in packed push metadata)
        topk_weights[0, 0] = -topk_weights[0, 0]
    if routing == 'masked':
        topk_idx.masked_fill_(torch.rand(topk_idx.shape, device='cuda') < 0.3, -1)
    return topk_idx, topk_weights


def make_inputs(step: int, rank_idx: int, num_tokens: int, hidden: int) -> torch.Tensor:
    torch.manual_seed(1000 * step + rank_idx)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
    if step == 0 and num_tokens > 0:
        # Exercise zero rows, negative sign bits (bit 31 = 1 in packed FP8 words), and crisp powers of two
        x[0].zero_()
        if num_tokens > 1:
            x[1].fill_(-0.25)
    return x


def capture_configs(fn) -> Tuple[torch.Tensor, Set[PrintedConfig]]:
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
        configs = {
            PrintedConfig(shared_l2_last=(m.group(1) == 'true'), block_m=int(m.group(2)),
                          store_block_m_l1=int(m.group(3)), num_split_act_stages=int(m.group(4)),
                          shared_sentinel=(m.group(5) == '1'), use_shared_sentinel=(m.group(6) == '1'),
                          early_dispatch=(m.group(7) == '1'))
            for m in _CONFIG_LINE.finditer(f.read())
        }
    return result, configs


class EnvScope:
    def __init__(self, overrides: Dict[str, Optional[str]]):
        self.overrides = overrides
        self.prev: Dict[str, Optional[str]] = {}

    def __enter__(self):
        for k, v in self.overrides.items():
            self.prev[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, exc_type, exc, tb):
        for k, v in self.prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    os.environ['DG_PRINT_CONFIGS'] = '1'
    hidden, inter = args.hidden, args.intermediate_hidden
    num_experts, num_topk, num_shared = args.num_experts, args.num_topk, args.num_shared_experts
    num_local_experts = num_experts // num_ranks
    num_max_tokens_per_rank = args.num_max_tokens_per_rank
    mma_type = 'fp8xfp4'
    sf_layout = deep_gemm.transform_sf_into_required_layout
    is_sm103 = torch.cuda.get_device_capability() == (10, 3)

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, inter,
        num_shared_experts=num_shared, mma_type=mma_type)
    generator = torch.Generator(device='cuda').manual_seed(rank_idx)

    def packed_fp4(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w = torch.randint(0, 120, (num_local_experts, n, k // 2), dtype=torch.uint8, device='cuda', generator=generator)
        sf = torch.full((num_local_experts, n, k // 32), 0.015625, device='cuda')
        return w.view(torch.int8), sf_layout(sf, n, k, (1, 32), num_local_experts)

    l1_weights, l2_weights = deep_gemm.transform_weights_for_mega_moe(
        packed_fp4(inter * 2, hidden), packed_fp4(hidden, inter), 'swiglu', mma_type)

    def fp8(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w = (torch.randn((n, k), device='cuda', generator=generator) * 0.02).to(torch.float8_e4m3fn)
        return w, sf_layout(torch.full((n // 128, k // 32), 0.015625, device='cuda'), n, k, (128, 32))

    shared_l1_weights, shared_l2_weights = deep_gemm.transform_weights_for_mega_moe(
        fp8(inter * num_shared * 2, hidden), fp8(hidden, inter * num_shared))
    buffer.shared_l1_acts_sf.fill_(0x7f7f7f7f)

    def launch(overrides: Dict[str, Optional[str]], x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
               stats: torch.Tensor, min_rows: int = 1) -> torch.Tensor:
        num_tokens = x.size(0)
        num_rows = max(num_tokens, min_rows)
        with EnvScope(overrides):
            buffer.x[:num_rows].zero_()
            buffer.x_sf[:num_rows].fill_(0x7f7f7f7f)
            buffer.topk_idx[:num_rows].fill_(-1)
            buffer.topk_weights[:num_rows].zero_()
            if num_tokens > 0:
                deep_gemm.mega_moe_pre_dispatch(
                    x, topk_idx, topk_weights, buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                    num_tokens, 32, mma_type)
            y = torch.empty((num_rows, hidden), dtype=torch.bfloat16, device='cuda')
            deep_gemm.fp8_fp4_mega_moe(
                y, l1_weights, l2_weights, buffer,
                shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                cumulative_local_expert_recv_stats=stats, recipe=(1, 1, 32),
                fast_math=bool(args.fast_math))
            torch.cuda.synchronize()
        return y[:num_tokens]

    saw_shared_l2_last = False
    saw_bm128_split_rings = False
    saw_shared_sentinel = False
    saw_early_dispatch = False
    for load in (1, 2, 7, 16, 17, 20, 21, 22, 48, 64, 65, 96, 97, 105, 128, 157, 192, 209, 255, 256, 257, 384, 512,
                 (16, 0), (20, 21), (21, 22), (96, 97), (105, 106), (256, 257), (1, 300), (300, 1), (512, 64), (0, 0)):
        max_batch = max(load if isinstance(load, tuple) else (load, ))
        ref_rows = max(300, max_batch)
        if ref_rows > num_max_tokens_per_rank:
            continue
        num_tokens = load if isinstance(load, int) else load[rank_idx % 2]
        num_rows = max(num_tokens, 1)
        for routing in _ROUTINGS:
            for step in range(args.num_steps):
                x = make_inputs(step, rank_idx, num_tokens, hidden)
                topk_idx, topk_weights = make_routing(routing, num_tokens, num_experts, num_topk, rank_idx, num_ranks)
                ref_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                opt_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                dist.barrier()
                y_ref, _ = capture_configs(
                    lambda: launch(_BASELINE_TILE_OVERRIDES, x, topk_idx, topk_weights, ref_stats, min_rows=ref_rows))
                dist.barrier()
                y_opt, opt_configs = capture_configs(lambda: launch({}, x, topk_idx, topk_weights, opt_stats))
                dist.barrier()
                queried_bm = deep_gemm.get_block_m_for_mega_moe(
                    num_ranks, num_experts, num_max_tokens_per_rank, num_rows, num_topk, mma_type)
                for cfg in opt_configs:
                    assert cfg.block_m == queried_bm
                    if is_sm103:
                        assert cfg.shared_sentinel and cfg.use_shared_sentinel == (num_rows <= 256)
                        assert cfg.early_dispatch == (num_rows <= 256)
                        expected_l2_last = (cfg.block_m <= 16 and num_rows <= 16) or (
                            cfg.use_shared_sentinel and cfg.block_m <= 64)
                        assert cfg.shared_l2_last == expected_l2_last
                        if cfg.block_m == 128 and num_local_experts <= 64:
                            assert cfg.store_block_m_l1 == 16 and cfg.num_split_act_stages == 8
                    saw_shared_l2_last |= cfg.shared_l2_last
                    saw_bm128_split_rings |= (cfg.block_m == 128 and cfg.num_split_act_stages == 8)
                    saw_shared_sentinel |= cfg.use_shared_sentinel
                    saw_early_dispatch |= cfg.early_dispatch
                assert torch.equal(y_opt.view(torch.int16), y_ref.view(torch.int16))
                assert torch.equal(opt_stats, ref_stats)
    if is_sm103:
        assert saw_shared_l2_last and saw_shared_sentinel and saw_early_dispatch
        if num_local_experts <= 64:
            assert saw_bm128_split_rings
    dist.barrier()
    buffer.destroy()
    dist_print('OK `shared_l2_last`', once_in_node=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=2)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=1024)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--intermediate-hidden', type=int, default=512)
    parser.add_argument('--num-experts', type=int, default=None)
    parser.add_argument('--num-topk', type=int, default=6)
    parser.add_argument('--num-shared-experts', type=int, default=1)
    parser.add_argument('--fast-math', type=int, default=1)
    parser.add_argument('--num-steps', type=int, default=2, help='fresh inputs per load and routing')
    args = parser.parse_args()
    if args.num_experts is None:
        args.num_experts = 64 if (args.num_processes <= 8 and 64 % args.num_processes == 0) else max(8, args.num_topk) * args.num_processes
    assert args.num_shared_experts > 0, 'the optimizations only exist with shared experts'
    assert args.num_experts % args.num_processes == 0
    assert args.num_experts // args.num_processes >= args.num_topk, 'local-only routing needs top-k local experts'
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
    sys.exit(0)
