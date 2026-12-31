# SM103 FP8 x FP4 decode optimizations of the fused Mega MoE kernel next to shared experts:
#
#   1. `shared_l2_last` (`MegaMoEConfig::shared_l2_last`): on 16-row tiles (<= 16 tokens) and 64-row tiles with
#      non-blocking sentinel combine, shared-expert L2 tasks are claimed after the routed tasks.
#   2. `bm128` (`MegaMoEConfig::num_split_act_stages`): 128-row tiles take 16/8 store tiles, SIMT pull and separate
#      activation / weight TMA rings (8 activation / 9 weight stages), replacing 64-row tiles once experts average
#      24 rows (matching `get_block_m_for_mega_moe`).
#   3. `shared_sentinel` (`MegaMoEConfig::shared_sentinel`, `use_shared_sentinel`): launches up to 256 tokens per rank
#      combine by polling sentinel rows across all four unused ring-signal tails, with one extra row per token for the
#      shared experts' output (accumulated first) and non-blocking epilogue handoff.
#   4. `early_dispatch` (`MegaMoEConfig::early_dispatch`): launches up to 256 tokens publish expert counts before the
#      2-CTA cluster sync, inline singleton slots when sentinel combine is active, poll totals once per pull CTA, and
#      fall back from per-expert pull when a hot expert exceeds its dedicated warp groups.
#   5. `sender_push` (`MegaMoEConfig::sender_push`): for 512B-aligned hidden sizes up to 8192B (`gran_k` SFs <= 64
#      words), launches up to `min(48, num_local_experts)` tokens push deduplicated lossless bit-31 sentinel packets
#      from idle pre-`cluster_sync` CTAs into the unused 2-parity tail of `src_token_topk_idx` without a sender
#      `fence.acq_rel.sys`.
#
# In-process bitwise-exact verification (no feature switches):
#   - Padding the exact same `num_tokens` inputs with masked (`topk_idx = -1`) rows up to `>= 300` rows under upstream
#     `DG_MEGA_MOE_TILES=2,64,32,32,128,2` + `DG_MEGA_MOE_SIMT_PULL=0` forces the unoptimized general dispatch +
#     ordinary TMA combine + single-ring TMA pull + `shared_l2_last=false` reference path on the same binary, while
#     leaving valid routes and per-row shared-expert math unchanged (`torch.equal` on `y.view(torch.int16)` and
#     expert receive counts).
#   - Also checks pure switchless masked-300 padding (`overrides = {}`), heuristic config boundaries via
#     `DG_PRINT_CONFIGS=1`, `get_block_m_for_mega_moe` agreement, asymmetric arrival skew (`cuda._sleep`),
#     `DG_MEGA_MOE_PULL_TOKENS=4` (`kBatchedPull`) on `SingleRound` `PerExpert` launches and mixed peers,
#     multi-parity back-to-back asymmetric `set_num_sms` across `kMinSenderPushSMs`, 4-step input-swapped
#     CUDA Graph replays, and `num_shared_experts=0` / `DG_USE_FP8_COMBINE=1` / `fp8xfp8` isolation.
#
# Usage:
#   python3 sgl_deep_gemm/tests/test_mega_moe_decode_opt.py --num-processes 8
#   python3 sgl_deep_gemm/tests/test_mega_moe_decode_opt.py --num-processes 8 --hidden 5120 \
#       --intermediate-hidden 2304 --num-experts 384 --num-max-tokens-per-rank 4096

import argparse
from dataclasses import dataclass
import math
import os
import re
import sys
import tempfile
import torch
import torch.distributed as dist
from typing import Dict, List, Optional, Set, Tuple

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
    sender_push: bool


_CONFIG_LINE = re.compile(
    r'shared_l2_last=(true|false),.*?\): MegaMoEConfig\(block_m=(\d+),.*?store_block_m_l1=(\d+),'
    r'.*?num_split_act_stages=(\d+), shared_sentinel=(\d), use_shared_sentinel=(\d),'
    r' early_dispatch=(\d), sender_push=(\d)')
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
    """Runs `fn` and returns its result with the `DG_PRINT_CONFIGS` lines written by the C++ heuristic."""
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
            PrintedConfig(
                shared_l2_last=(m.group(1) == 'true'),
                block_m=int(m.group(2)),
                store_block_m_l1=int(m.group(3)),
                num_split_act_stages=int(m.group(4)),
                shared_sentinel=(m.group(5) == '1'),
                use_shared_sentinel=(m.group(6) == '1'),
                early_dispatch=(m.group(7) == '1'),
                sender_push=(m.group(8) == '1'),
            )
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


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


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
    num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    num_sms = (num_sms // 2) * 2

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, inter,
        num_shared_experts=num_shared, mma_type=mma_type)

    num_ring_tokens = buffer.l1_acts.size(0)
    k_num_max_ring_blocks = 1 << 20
    reserved_ring_blocks = align_up(math.ceil(num_ring_tokens / 16), 4)
    if (1 < num_ranks <= 16 and num_topk <= 16 and hidden > 0 and hidden % 256 == 0 and
            reserved_ring_blocks < k_num_max_ring_blocks):
        rem_ring_blocks = k_num_max_ring_blocks - reserved_ring_blocks
        words_per_tok = (num_topk + 1) * (hidden // 8)
        bank0_toks = (rem_ring_blocks // 2) // words_per_tok
        bank123_toks = (rem_ring_blocks // 4) // words_per_tok
        max_shared_sentinel_tokens = min(256, bank0_toks + 3 * bank123_toks)
    else:
        max_shared_sentinel_tokens = 0
    can_shared_sentinel = is_sm103 and max_shared_sentinel_tokens >= 64
    can_early_dispatch = is_sm103 and num_ranks > 1 and num_sms > num_ranks
    max_early_dispatch_tokens = max_shared_sentinel_tokens if can_shared_sentinel else 256
    can_bm128_simt = (
        is_sm103 and num_local_experts <= 64 and hidden <= 8192 and
        (hidden <= 4096 or hidden == 5120 or hidden % 1024 == 0)
    )

    max_push_tokens = min(48, num_local_experts)
    push_sf_words = hidden // 128
    push_raw_words = (hidden // 512) * 4 + math.ceil(push_sf_words / 32) + 1
    push_encoded_u4 = math.ceil(push_raw_words / 3)
    push_packet_u32 = push_encoded_u4 * 32 * 4
    can_sender_push = (
        can_shared_sentinel and num_ranks > 1 and num_ranks <= 16 and max_push_tokens > 0 and
        512 <= hidden <= 8192 and hidden % 512 == 0 and hidden % 128 == 0 and push_sf_words <= 64 and
        num_topk + 1 <= 32 and
        num_max_tokens_per_rank >= max_push_tokens * num_topk + push_packet_u32 and
        num_max_tokens_per_rank % 4 == 0
    )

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

    dist_print(f'Config: {num_ranks} ranks x {num_local_experts} local experts, top-{num_topk}, hidden={hidden}, '
               f'inter={inter}, {num_max_tokens_per_rank} max tokens/rank, {num_shared} shared experts '
               f'(can_sender_push={can_sender_push}, max_push_tokens={max_push_tokens})',
               once_in_node=True)

    def launch(overrides: Dict[str, Optional[str]], x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
               stats: torch.Tensor, min_rows: int = 1, skew_cycles: int = 0) -> torch.Tensor:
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
            if skew_cycles > 0:
                torch.cuda._sleep(skew_cycles)
            y = torch.empty((num_rows, hidden), dtype=torch.bfloat16, device='cuda')
            deep_gemm.fp8_fp4_mega_moe(
                y, l1_weights, l2_weights, buffer,
                shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                cumulative_local_expert_recv_stats=stats, recipe=(1, 1, 32),
                fast_math=bool(args.fast_math))
            torch.cuda.synchronize()
        return y[:num_tokens]

    # 1. Switchless bitwise equality across all decode & medium-batch protocol boundaries:
    #    - SingleRound / MultiRound / General cutoffs (1, 7, 8, 9, 16, 17, 20, 21, 22)
    #    - SenderPush boundaries (`max_push_tokens - 1`, `max_push_tokens`, `max_push_tokens + 1`, 32, 47, 48, 49)
    #    - MultiRound index-first transition (96, 97) and 4-bank sentinel transitions (64/65, 104/105/106, 128/129,
    #      156/157/158, 192/193, 208/209/210, 255/256/257, 300, 384, 512, 768)
    #    - Mixed even/odd rank batches (idle ranks, pushing vs non-pushing, sentinel vs ordinary combine, BM=16/64/128)
    bm128_threshold = math.ceil(24 * num_experts / (num_ranks * num_topk))
    raw_loads: List[object] = [
        1, 2, 7, 8, 9, 16, 17, 20, 21, 22,
        max(1, max_push_tokens - 1), max_push_tokens, max_push_tokens + 1,
        32, 47, 48, 49, 63, 64, 65, 96, 97,
        max(1, bm128_threshold - 1), bm128_threshold, bm128_threshold + 1,
        104, 105, 106, 127, 128, 129, 156, 157, 158, 192, 193, 208, 209, 210,
        max(1, max_early_dispatch_tokens - 1), max_early_dispatch_tokens, max_early_dispatch_tokens + 1,
        255, 256, 257, 300, 384, 512, 768,
        (0, 0), (16, 0), (0, 5), (8, 33), (20, 21), (21, 22),
        (max_push_tokens, max_push_tokens + 1), (48, 49), (4, 65), (96, 97),
        (105, 106), (157, 300), (209, 0),
        (max_early_dispatch_tokens, max_early_dispatch_tokens + 1),
        (256, 257), (1, 256), (1, 300), (300, 1),
        (max_push_tokens, 300), (512, 64), (700, 129),
    ]
    if max_shared_sentinel_tokens > 0:
        raw_loads.extend([
            max(1, max_shared_sentinel_tokens - 1),
            max_shared_sentinel_tokens,
            max_shared_sentinel_tokens + 1,
        ])
    seen_loads: Set[object] = set()
    loads: List[object] = []
    for ld in raw_loads:
        if ld not in seen_loads:
            seen_loads.add(ld)
            loads.append(ld)

    saw_shared_l2_last_16 = False
    saw_shared_l2_last_64 = False
    saw_bm128_split_rings = False
    saw_shared_sentinel = False
    saw_early_dispatch = False
    saw_sender_push = False
    saw_general_above_cutoff = False
    num_checked = 0

    for load in loads:
        max_batch = max(load if isinstance(load, tuple) else (load, ))
        ref_rows = max(300, max_early_dispatch_tokens + 1, max_batch)
        if ref_rows > num_max_tokens_per_rank:
            continue
        num_tokens = load if isinstance(load, int) else load[rank_idx % 2]
        num_rows = max(num_tokens, 1)
        tiles: Set[int] = set()
        for routing in _ROUTINGS:
            for step in range(args.num_steps):
                x = make_inputs(step, rank_idx, num_tokens, hidden)
                topk_idx, topk_weights = make_routing(
                    routing, num_tokens, num_experts, num_topk, rank_idx, num_ranks)

                ref_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                opt_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')

                dist.barrier()
                y_ref, ref_configs = capture_configs(
                    lambda: launch(_BASELINE_TILE_OVERRIDES, x, topk_idx, topk_weights, ref_stats, min_rows=ref_rows))
                dist.barrier()
                y_opt, opt_configs = capture_configs(
                    lambda: launch({}, x, topk_idx, topk_weights, opt_stats))
                dist.barrier()

                tag = f'[{load}, {routing}, step {step}] rank {rank_idx}'
                queried_bm = deep_gemm.get_block_m_for_mega_moe(
                    num_ranks, num_experts, num_max_tokens_per_rank, num_rows, num_topk, mma_type)

                for rcfg in ref_configs:
                    assert (rcfg.block_m == 64 and rcfg.store_block_m_l1 == 32 and rcfg.num_split_act_stages == 0 and
                            not rcfg.shared_l2_last and not rcfg.use_shared_sentinel and not rcfg.early_dispatch), \
                        f'{tag}: baseline padded reference stayed on an optimized path: {rcfg}'

                for cfg in opt_configs:
                    tiles.add(cfg.block_m)
                    assert cfg.block_m == queried_bm, \
                        f'{tag}: kernel BLOCK_M {cfg.block_m} != get_block_m_for_mega_moe {queried_bm}'
                    if is_sm103:
                        assert cfg.shared_sentinel == can_shared_sentinel, \
                            f'{tag}: unexpected shared_sentinel={cfg.shared_sentinel} vs {can_shared_sentinel}: {cfg}'
                        expected_use_sentinel = can_shared_sentinel and (num_rows <= max_shared_sentinel_tokens)
                        assert cfg.use_shared_sentinel == expected_use_sentinel, \
                            f'{tag}: unexpected use_shared_sentinel={cfg.use_shared_sentinel} at {num_rows}'
                        expected_early_dispatch = can_early_dispatch and (num_rows <= max_early_dispatch_tokens)
                        assert cfg.early_dispatch == expected_early_dispatch, \
                            f'{tag}: unexpected early_dispatch={cfg.early_dispatch} at {num_rows}'
                        assert cfg.sender_push == can_sender_push, \
                            f'{tag}: unexpected sender_push={cfg.sender_push} vs expected {can_sender_push}'
                        expected_l2_last = (cfg.block_m <= 16 and num_rows <= 16) or (
                            cfg.use_shared_sentinel and cfg.block_m <= 64)
                        assert cfg.shared_l2_last == expected_l2_last, \
                            f'{tag}: unexpected shared_l2_last={cfg.shared_l2_last} on {cfg}'
                        if cfg.block_m == 128 and can_bm128_simt:
                            assert cfg.store_block_m_l1 == 16 and cfg.num_split_act_stages == 8, \
                                f'{tag}: expected 16/8 stores and 8 split act stages on 128-row tile: {cfg}'
                        else:
                            assert cfg.num_split_act_stages == 0, f'{tag}: unexpected split rings on {cfg}'
                            if cfg.block_m == 128:
                                assert cfg.store_block_m_l1 == 32, \
                                    f'{tag}: expected 32-row L1 store tile when SIMT pull is off on 128-row tile: {cfg}'
                    saw_shared_l2_last_16 |= cfg.shared_l2_last and cfg.block_m == 16
                    saw_shared_l2_last_64 |= cfg.shared_l2_last and cfg.block_m == 64
                    saw_bm128_split_rings |= cfg.block_m == 128 and cfg.num_split_act_stages == 8
                    saw_shared_sentinel |= cfg.use_shared_sentinel
                    saw_early_dispatch |= cfg.early_dispatch
                    saw_sender_push |= cfg.sender_push and num_rows <= max_push_tokens
                    saw_general_above_cutoff |= (
                        num_rows > max_early_dispatch_tokens and not cfg.use_shared_sentinel and not cfg.early_dispatch
                    )

                assert torch.isfinite(y_ref).all(), f'{tag}: non-finite reference output'
                num_received = opt_stats.sum().clone()
                dist.all_reduce(num_received, group=group)
                num_routed = (topk_idx >= 0).sum().to(torch.int)
                dist.all_reduce(num_routed, group=group)
                assert num_received.item() == num_routed.item(), \
                    f'{tag}: received {num_received.item()} selections, routed {num_routed.item()}'
                assert torch.equal(y_opt.view(torch.int16), y_ref.view(torch.int16)), \
                    f'{tag}: output mismatch vs padded baseline, max |delta| ' \
                    f'{(y_opt.float() - y_ref.float()).abs().max().item() if num_tokens else 0:.3e}'
                assert torch.equal(opt_stats, ref_stats), f'{tag}: expert receive count mismatch'
                num_checked += 1

                # Also check pure zero-env masked-300 padding (BM=128 General+Normal vs decode protocol) once per load
                if step == 0 and routing == 'uniform' and max_batch <= max_early_dispatch_tokens:
                    pad_rows = max(300, max_early_dispatch_tokens + 1)
                    if pad_rows <= num_max_tokens_per_rank:
                        pad_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                        dist.barrier()
                        y_pad = launch({}, x, topk_idx, topk_weights, pad_stats, min_rows=pad_rows)
                        dist.barrier()
                        assert torch.equal(y_opt.view(torch.int16), y_pad.view(torch.int16)), \
                            f'{tag}: output mismatch vs pure switchless {pad_rows}-row masked reference'
                        assert torch.equal(opt_stats, pad_stats), \
                            f'{tag}: stats mismatch vs pure switchless {pad_rows}-row masked reference'

        dist_print(f' > [{str(load):>10s} tokens/rank] BLOCK_M {sorted(tiles)}, {len(_ROUTINGS)} routings x '
                   f'{args.num_steps} steps: bitwise equal', once_in_node=True)

    if is_sm103:
        if math.ceil(2 * num_experts / (num_ranks * num_topk)) >= 2:
            assert saw_shared_l2_last_16, f'rank {rank_idx}: never exercised shared_l2_last on 16-row tile'
        if can_shared_sentinel and bm128_threshold > 17:
            assert saw_shared_l2_last_64, f'rank {rank_idx}: never exercised shared_l2_last on 64-row tile'
        if can_bm128_simt and bm128_threshold <= num_max_tokens_per_rank:
            assert saw_bm128_split_rings, f'rank {rank_idx}: never exercised 128-row split-ring tile'
        if can_shared_sentinel:
            assert saw_shared_sentinel, f'rank {rank_idx}: never exercised shared_sentinel'
        if can_early_dispatch:
            assert saw_early_dispatch, f'rank {rank_idx}: never exercised early_dispatch'
        if max_early_dispatch_tokens + 1 <= num_max_tokens_per_rank:
            assert saw_general_above_cutoff, f'rank {rank_idx}: never exercised general path above cutoff'
        if can_sender_push:
            assert saw_sender_push, f'rank {rank_idx}: never exercised sender_push'
    dist_print(f'OK `decode_opt_matrix` ({num_checked} bitwise comparisons per rank)', once_in_node=True)

    # 2. Arrival-skew & mixed-peer / batched-pull protocol checks:
    #    - Asymmetric rank arrival skew (`cuda._sleep`) across SingleRound, SenderPush and 4-bank sentinel
    #    - `DG_MEGA_MOE_PULL_TOKENS=4` (`kBatchedPull`) on `SingleRound` `PerExpert` launches (`M=16`, `M=17`) and
    #      mixed pushing / non-pushing peers (verifying trailing non-full pull batches flush cleanly)
    cross_cases: List[Tuple[str, object, Dict[str, Optional[str]], int]] = [
        ('skew_single_vs_multi_round', (1, 21), {}, 400_000 if rank_idx % 2 == 1 else 0),
        ('skew_push_vs_general_peer', (max_push_tokens, 300), {}, 400_000 if rank_idx % 2 == 0 else 0),
        ('skew_four_bank_sentinel', (105, 256), {}, 300_000 if rank_idx == 0 else 0),
        ('mixed_batched_pull_next_to_push', (min(17, max_push_tokens), 300),
         {'DG_MEGA_MOE_PULL_TOKENS': '4' if rank_idx % 2 == 1 else None}, 0),
        ('batched_pull_single_round_per_expert', 16,
         {'DG_MEGA_MOE_SIMT_PULL': '0', 'DG_MEGA_MOE_PULL_TOKENS': '4'}, 0),
        ('batched_pull_single_round_mixed_peer', (min(17, max_push_tokens), 300),
         {'DG_MEGA_MOE_SIMT_PULL': '0', 'DG_MEGA_MOE_PULL_TOKENS': '4'}, 0),
    ]
    for case_name, load, test_overrides, skew_cycles in cross_cases:
        max_load = max(load if isinstance(load, tuple) else (load, ))
        ref_rows = max(300, max_load)
        if ref_rows > num_max_tokens_per_rank:
            continue
        num_tokens = load if isinstance(load, int) else load[rank_idx % 2]
        for routing in ('uniform', 'masked', 'local', 'hot'):
            x = make_inputs(0, rank_idx, num_tokens, hidden)
            topk_idx, topk_weights = make_routing(routing, num_tokens, num_experts, num_topk, rank_idx, num_ranks)
            ref_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            opt_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            dist.barrier()
            y_ref = launch(_BASELINE_TILE_OVERRIDES, x, topk_idx, topk_weights, ref_stats, min_rows=ref_rows)
            dist.barrier()
            y_opt = launch(test_overrides, x, topk_idx, topk_weights, opt_stats, skew_cycles=skew_cycles)
            dist.barrier()
            assert torch.equal(y_ref.view(torch.int16), y_opt.view(torch.int16)), \
                f'[{case_name}, {routing}] rank {rank_idx}: output mismatch'
            assert torch.equal(ref_stats, opt_stats), f'[{case_name}, {routing}] rank {rank_idx}: stats mismatch'
        dist_print(f'OK `{case_name}` ({load} tokens/rank)', once_in_node=True)

    # 2b. Alternating General <-> SenderPush 2-parity hot-routing stress sequence + asymmetric per-rank `set_num_sms`
    if 300 <= num_max_tokens_per_rank:
        parity_seq = [
            ('r', 7), ('o', 7), ('r', 8), ('o', 1), ('r', 8),
            ('o', min(22, max_push_tokens)), ('r', 7), ('o', max_push_tokens), ('r', 8),
        ]
        expected_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for n_tok in sorted({n for _, n in parity_seq}):
            x_s = make_inputs(30 + n_tok, rank_idx, n_tok, hidden)
            idx_s, w_s = make_routing('hot', n_tok, num_experts, num_topk, rank_idx, num_ranks)
            st_s = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            dist.barrier()
            y_s = launch(_BASELINE_TILE_OVERRIDES, x_s, idx_s, w_s, st_s, min_rows=300)
            dist.barrier()
            expected_cache[n_tok] = (x_s, idx_s, w_s, y_s, st_s)
        for rep in range(4):
            for step_i, (kind, n_tok) in enumerate(parity_seq):
                x_s, idx_s, w_s, y_exp, st_exp = expected_cache[n_tok]
                st_cur = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                dist.barrier()
                if kind == 'r':
                    y_cur = launch(_BASELINE_TILE_OVERRIDES, x_s, idx_s, w_s, st_cur, min_rows=300)
                else:
                    y_cur = launch({}, x_s, idx_s, w_s, st_cur)
                dist.barrier()
                assert torch.equal(y_cur.view(torch.int16), y_exp.view(torch.int16)), \
                    f'[parity_hot_seq rep={rep} step={step_i} {kind}{n_tok}] rank {rank_idx}: output mismatch'
                assert torch.equal(st_cur, st_exp), \
                    f'[parity_hot_seq rep={rep} step={step_i} {kind}{n_tok}] rank {rank_idx}: stats mismatch'
        dist_print(f'OK `parity_hot_transition_seq` ({4 * len(parity_seq)} alternating General/Push launches)',
                   once_in_node=True)

        # Asymmetric `set_num_sms` across opposite sides of `kMinSenderPushSMs`:
        # full-SM sender ranks (`>= min_sender_push_sms`) push directly to experts on reduced-SM receiver ranks
        # (`< min_sender_push_sms`), while reduced-SM ranks suppress push emission and run consecutively across
        # multiple 2-parity wraparounds without intervening padded launches (verifying unpack + `.sys` slot cleanup).
        num_push_ctas = math.ceil(max_push_tokens * num_ranks / 4)
        shared_l1_wave_sms = align_up(math.ceil(num_shared * 2 * inter / 128), 2)
        min_sender_push_sms = align_up(num_ranks, 2) + align_up(num_push_ctas, 2) + shared_l1_wave_sms
        saved_sms = deep_gemm.get_num_sms()
        reduced_sms = max(align_up(num_ranks + 2, 2), min(20, max(2, min_sender_push_sms - 2)))
        if can_sender_push and min_sender_push_sms <= saved_sms:
            assert reduced_sms < min_sender_push_sms, \
                f'expected reduced_sms ({reduced_sms}) < min_sender_push_sms ({min_sender_push_sms})'
        if can_sender_push and reduced_sms < min_sender_push_sms <= saved_sms:
            asym_batches = [7, 16, min(22, max_push_tokens), 5, 7, 1]
            asym_cases: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            dst_peer = (rank_idx + 1) % num_ranks
            peer_expert_base = dst_peer * num_local_experts
            for step_i, n_tok in enumerate(asym_batches):
                x_a = make_inputs(60 + step_i, rank_idx, n_tok, hidden)
                # Route every token on `rank_idx` to `num_topk` experts on `dst_peer` (opposite parity rank)
                idx_offsets = (torch.arange(n_tok, device='cuda').unsqueeze(1) +
                               torch.arange(num_topk, device='cuda').unsqueeze(0)) % num_local_experts
                idx_a = (peer_expert_base + idx_offsets).to(torch.int32)
                torch.manual_seed(6000 + 100 * step_i + rank_idx)
                w_a = torch.rand((n_tok, num_topk), dtype=torch.float32, device='cuda') + 0.05
                w_a[0, 0] = -w_a[0, 0]
                st_ref = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                dist.barrier()
                y_ref = launch(_BASELINE_TILE_OVERRIDES, x_a, idx_a, w_a, st_ref, min_rows=300)
                dist.barrier()
                asym_cases.append((n_tok, x_a, idx_a, w_a, y_ref, st_ref))

            saw_reduced_sms_cfg = False
            try:
                for reduced_parity in (1, 0):
                    deep_gemm.set_num_sms(reduced_sms if (rank_idx % 2 == reduced_parity) else saved_sms)
                    dist.barrier()
                    for step_i, (n_tok, x_a, idx_a, w_a, y_ref, st_ref) in enumerate(asym_cases):
                        st_asym = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                        y_asym, asym_cfgs = capture_configs(lambda: launch({}, x_a, idx_a, w_a, st_asym))
                        dist.barrier()
                        if rank_idx % 2 == reduced_parity and step_i == 0:
                            assert len(asym_cfgs) > 0, \
                                f'[asym_sms role={reduced_parity}] rank {rank_idx}: expected fresh PrintedConfig at reduced_sms'
                            saw_reduced_sms_cfg = True
                        if is_sm103:
                            for cfg in asym_cfgs:
                                assert cfg.sender_push == can_sender_push, \
                                    f'[asym_sms role={reduced_parity} step={step_i} M={n_tok}] rank {rank_idx}: {cfg}'
                        assert torch.equal(y_asym.view(torch.int16), y_ref.view(torch.int16)), \
                            f'[asym_sms role={reduced_parity} step={step_i} M={n_tok}] rank {rank_idx}: output mismatch'
                        assert torch.equal(st_asym, st_ref), \
                            f'[asym_sms role={reduced_parity} step={step_i} M={n_tok}] rank {rank_idx}: stats mismatch'
            finally:
                deep_gemm.set_num_sms(saved_sms)
                dist.barrier()
            assert saw_reduced_sms_cfg, f'rank {rank_idx}: never captured PrintedConfig under reduced_sms={reduced_sms}'
            dist_print(f'OK `asymmetric_num_sms` ({saved_sms} vs {reduced_sms} SMs across min={min_sender_push_sms}, '
                       f'2 roles x {len(asym_cases)} back-to-back parity-wrap launches)', once_in_node=True)

    # 3. Multi-step CUDA Graph capture & input-swap replay (verifies 2-parity flip and push/sentinel slot cleanup)
    graph_batches = sorted({7, max_push_tokens, 200})
    for graph_tokens in graph_batches:
        if max(300, graph_tokens) > num_max_tokens_per_rank:
            continue
        y_graph = torch.empty((graph_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        stats_graph = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
        x0 = make_inputs(10, rank_idx, graph_tokens, hidden)
        idx0, w0 = make_routing('uniform', graph_tokens, num_experts, num_topk, rank_idx, num_ranks)

        def prepare_buffer(x_in: torch.Tensor, idx_in: torch.Tensor, w_in: torch.Tensor):
            deep_gemm.mega_moe_pre_dispatch(
                x_in, idx_in, w_in, buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                graph_tokens, 32, mma_type)

        # Warmup before capture so JIT compilation finishes outside stream capture
        prepare_buffer(x0, idx0, w0)
        deep_gemm.fp8_fp4_mega_moe(
            y_graph, l1_weights, l2_weights, buffer,
            shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
            cumulative_local_expert_recv_stats=stats_graph, recipe=(1, 1, 32), fast_math=bool(args.fast_math))
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            deep_gemm.fp8_fp4_mega_moe(
                y_graph, l1_weights, l2_weights, buffer,
                shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                cumulative_local_expert_recv_stats=stats_graph, recipe=(1, 1, 32), fast_math=bool(args.fast_math))
        torch.cuda.synchronize()
        dist.barrier()

        for replay_step in range(4):
            routing = _ROUTINGS[replay_step % len(_ROUTINGS)]
            x_step = make_inputs(20 + replay_step, rank_idx, graph_tokens, hidden)
            idx_step, w_step = make_routing(routing, graph_tokens, num_experts, num_topk, rank_idx, num_ranks)
            prepare_buffer(x_step, idx_step, w_step)
            stats_graph.zero_()
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            y_replayed = y_graph.clone()
            stats_replayed = stats_graph.clone()
            dist.barrier()

            ref_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            y_eager_ref = launch(_BASELINE_TILE_OVERRIDES, x_step, idx_step, w_step, ref_stats, min_rows=300)
            dist.barrier()
            assert torch.equal(y_replayed.view(torch.int16), y_eager_ref.view(torch.int16)), \
                f'[cuda_graph M={graph_tokens} step {replay_step}] rank {rank_idx}: output mismatch vs padded baseline'
            assert torch.equal(stats_replayed, ref_stats), \
                f'[cuda_graph M={graph_tokens} step {replay_step}] rank {rank_idx}: stats mismatch vs padded baseline'
        del g
        dist_print(f'OK `cuda_graph` (M={graph_tokens}, 4 input-swapped replays bitwise equal to padded baseline)',
                   once_in_node=True)

    # 3b. True `(0, hidden)` empty-tensor launches with `residual` / `extra_residual` / `residual_out` across parity
    #     reuse (`(0, 8) -> (8, 8) -> (8, 8) -> (8, 0) -> (8, 8) -> (8, 8)`): PyTorch returns `data_ptr() == nullptr`
    #     for `(0, hidden)`, so both idle and active peers must still agree on ordinary combine (`combine_ready_count`).
    if 300 <= num_max_tokens_per_rank:
        res_loads = [(0, 8), (8, 8), (8, 8), (8, 0), (8, 8), (8, 8)]
        dst_peer = (rank_idx + 1) % num_ranks
        peer_expert_base = dst_peer * num_local_experts
        res_cases = []
        for step_i, pair_m in enumerate(res_loads):
            m_tok = pair_m[rank_idx % 2]
            x_r = make_inputs(90 + step_i, rank_idx, m_tok, hidden)
            if m_tok > 0:
                idx_off = (torch.arange(m_tok, device='cuda').unsqueeze(1) +
                           torch.arange(num_topk, device='cuda').unsqueeze(0)) % num_local_experts
                idx_r = (peer_expert_base + idx_off).to(torch.int32)
                torch.manual_seed(9000 + 100 * step_i + rank_idx)
                w_r = torch.rand((m_tok, num_topk), dtype=torch.float32, device='cuda') + 0.05
            else:
                idx_r = torch.empty((0, num_topk), dtype=torch.int32, device='cuda')
                w_r = torch.empty((0, num_topk), dtype=torch.float32, device='cuda')
            torch.manual_seed(9500 + 100 * step_i + rank_idx)
            res_pad = torch.randn((300, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
            extra_pad = torch.randn((300, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
            res_out_pad = torch.empty((300, hidden), dtype=torch.bfloat16, device='cuda')
            st_ref = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            dist.barrier()
            with EnvScope(_BASELINE_TILE_OVERRIDES):
                buffer.x[:300].zero_()
                buffer.x_sf[:300].fill_(0x7f7f7f7f)
                buffer.topk_idx[:300].fill_(-1)
                buffer.topk_weights[:300].zero_()
                if m_tok > 0:
                    deep_gemm.mega_moe_pre_dispatch(
                        x_r, idx_r, w_r, buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                        m_tok, 32, mma_type)
                y_pad = torch.empty((300, hidden), dtype=torch.bfloat16, device='cuda')
                deep_gemm.fp8_fp4_mega_moe(
                    y_pad, l1_weights, l2_weights, buffer,
                    shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                    cumulative_local_expert_recv_stats=st_ref, recipe=(1, 1, 32), fast_math=bool(args.fast_math),
                    combine_epilogue=deep_gemm.MegaMoECombineEpilogue(
                        residual=res_pad, extra_residual=extra_pad, residual_out=res_out_pad))
                torch.cuda.synchronize()
            dist.barrier()
            res_t = res_pad[:m_tok].clone() if m_tok > 0 else torch.empty((0, hidden), dtype=torch.bfloat16, device='cuda')
            extra_t = extra_pad[:m_tok].clone() if m_tok > 0 else torch.empty((0, hidden), dtype=torch.bfloat16, device='cuda')
            res_cases.append((m_tok, x_r, idx_r, w_r, res_t, extra_t, y_pad[:m_tok].clone(), res_out_pad[:m_tok].clone(), st_ref))

        saw_zero_tok_res_cfg = False
        for step_i, (m_tok, x_r, idx_r, w_r, res_t, extra_t, y_exp, ro_exp, st_exp) in enumerate(res_cases):
            if m_tok == 0:
                assert res_t.data_ptr() == 0 and extra_t.data_ptr() == 0
            if m_tok > 0:
                deep_gemm.mega_moe_pre_dispatch(
                    x_r, idx_r, w_r, buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                    m_tok, 32, mma_type)
            y_cur = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device='cuda')
            ro_cur = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device='cuda')
            st_cur = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            dist.barrier()
            _, res_cfgs = capture_configs(lambda: deep_gemm.fp8_fp4_mega_moe(
                y_cur, l1_weights, l2_weights, buffer,
                shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                cumulative_local_expert_recv_stats=st_cur, recipe=(1, 1, 32), fast_math=bool(args.fast_math),
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(
                    residual=res_t, extra_residual=extra_t, residual_out=ro_cur)))
            dist.barrier()
            if m_tok == 0 and not saw_zero_tok_res_cfg:
                assert len(res_cfgs) > 0, f'[zero_tok_residual step={step_i}] rank {rank_idx}: empty PrintedConfig'
                saw_zero_tok_res_cfg = True
            for cfg in res_cfgs:
                assert not cfg.shared_sentinel and not cfg.use_shared_sentinel and not cfg.sender_push, \
                    f'[zero_tok_residual step={step_i} M={m_tok}] rank {rank_idx}: sentinel/push leaked into residual launch: {cfg}'
            assert torch.equal(y_cur.view(torch.int16), y_exp.view(torch.int16)), \
                f'[zero_tok_residual step={step_i} M={m_tok}] rank {rank_idx}: y mismatch'
            assert torch.equal(ro_cur.view(torch.int16), ro_exp.view(torch.int16)), \
                f'[zero_tok_residual step={step_i} M={m_tok}] rank {rank_idx}: residual_out mismatch'
            assert torch.equal(st_cur, st_exp), \
                f'[zero_tok_residual step={step_i} M={m_tok}] rank {rank_idx}: stats mismatch'
        assert saw_zero_tok_res_cfg, f'rank {rank_idx}: never exercised 0-token residual config'
        dist_print('OK `zero_token_residual_parity` (true (0, H) residual/extra_residual/residual_out across 6 parity launches)',
                   once_in_node=True)

    dist.barrier()
    buffer.destroy()

    # 4. Verify non-target configurations (`num_shared_experts=0`, `DG_USE_FP8_COMBINE=1`, `fp8xfp8`) keep all five
    #    SM103 FP8 x FP4 (BF16 combine) shared-expert decode optimizations off and match `get_block_m_for_mega_moe`
    no_shared_buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, inter,
        num_shared_experts=0, mma_type=mma_type)
    for m_check in (16, 64, 128, 200, 384):
        if m_check > num_max_tokens_per_rank:
            continue
        x_ns = make_inputs(0, rank_idx, m_check, hidden)
        idx_ns, w_ns = make_routing('uniform', m_check, num_experts, num_topk, rank_idx, num_ranks)
        deep_gemm.mega_moe_pre_dispatch(
            x_ns, idx_ns, w_ns, no_shared_buf.x, no_shared_buf.x_sf, no_shared_buf.topk_idx, no_shared_buf.topk_weights,
            m_check, 32, mma_type)
        y_ns = torch.empty((m_check, hidden), dtype=torch.bfloat16, device='cuda')
        dist.barrier()
        _, ns_configs = capture_configs(lambda: deep_gemm.fp8_fp4_mega_moe(
            y_ns, l1_weights, l2_weights, no_shared_buf, recipe=(1, 1, 32), fast_math=bool(args.fast_math)))
        dist.barrier()
        assert len(ns_configs) > 0, f'[no_shared M={m_check}] rank {rank_idx}: expected non-empty PrintedConfig'
        for cfg in ns_configs:
            assert (not cfg.shared_l2_last and cfg.num_split_act_stages == 0 and not cfg.shared_sentinel and
                    not cfg.use_shared_sentinel and not cfg.early_dispatch and not cfg.sender_push), \
                f'[no_shared M={m_check}] shared-expert decode optimization leaked into no-shared launch: {cfg}'
    dist.barrier()
    no_shared_buf.destroy()
    dist_print('OK `no_shared_isolation` (num_shared_experts=0 keeps all shared-expert decode flags off)',
               once_in_node=True)

    with EnvScope({'DG_USE_FP8_COMBINE': '1'}):
        fp8c_buf = deep_gemm.get_symm_buffer_for_mega_moe(
            group, num_experts, num_max_tokens_per_rank, num_topk, hidden, inter,
            num_shared_experts=num_shared, mma_type=mma_type)
        fp8c_buf.shared_l1_acts_sf.fill_(0x7f7f7f7f)
        for m_check in (16, 64, 96, 200, 384):
            if m_check > num_max_tokens_per_rank:
                continue
            x_fc = make_inputs(0, rank_idx, m_check, hidden)
            idx_fc, w_fc = make_routing('uniform', m_check, num_experts, num_topk, rank_idx, num_ranks)
            deep_gemm.mega_moe_pre_dispatch(
                x_fc, idx_fc, w_fc, fp8c_buf.x, fp8c_buf.x_sf, fp8c_buf.topk_idx, fp8c_buf.topk_weights,
                m_check, 32, mma_type)
            y_fc = torch.empty((m_check, hidden), dtype=torch.bfloat16, device='cuda')
            queried_fc_bm = deep_gemm.get_block_m_for_mega_moe(
                num_ranks, num_experts, num_max_tokens_per_rank, m_check, num_topk, mma_type)
            dist.barrier()
            _, fc_configs = capture_configs(lambda: deep_gemm.fp8_fp4_mega_moe(
                y_fc, l1_weights, l2_weights, fp8c_buf,
                shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                recipe=(1, 1, 32), fast_math=bool(args.fast_math)))
            dist.barrier()
            assert torch.isfinite(y_fc).all(), f'[fp8_combine M={m_check}] non-finite output'
            assert len(fc_configs) > 0, f'[fp8_combine M={m_check}] rank {rank_idx}: expected non-empty PrintedConfig'
            for cfg in fc_configs:
                assert cfg.block_m == queried_fc_bm, \
                    f'[fp8_combine M={m_check}] kernel BLOCK_M {cfg.block_m} != get_block_m_for_mega_moe {queried_fc_bm}'
                assert (not cfg.shared_l2_last and cfg.num_split_act_stages == 0 and not cfg.shared_sentinel and
                        not cfg.use_shared_sentinel and not cfg.early_dispatch and not cfg.sender_push), \
                    f'[fp8_combine M={m_check}] decode optimization leaked into DG_USE_FP8_COMBINE=1 launch: {cfg}'
        dist.barrier()
        fp8c_buf.destroy()
    dist_print('OK `fp8_combine_isolation` (DG_USE_FP8_COMBINE=1 keeps all five decode optimizations off)',
               once_in_node=True)

    del l1_weights, l2_weights
    torch.cuda.empty_cache()

    def routed_fp8(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w = torch.randint(0, 56, (num_local_experts, n, k), dtype=torch.uint8, device='cuda', generator=generator)
        sf = torch.full((num_local_experts, n, k // 32), 0.015625, device='cuda')
        return w.view(torch.float8_e4m3fn), sf_layout(sf, n, k, (1, 32), num_local_experts)

    fp8_l1_weights, fp8_l2_weights = deep_gemm.transform_weights_for_mega_moe(
        routed_fp8(inter * 2, hidden), routed_fp8(hidden, inter), 'swiglu', 'fp8xfp8')
    fp8x8_buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, inter,
        num_shared_experts=num_shared, mma_type='fp8xfp8')
    fp8x8_buf.shared_l1_acts_sf.fill_(0x7f7f7f7f)
    for m_check in (16, 64, 96, 200, 384):
        if m_check > num_max_tokens_per_rank:
            continue
        x_f8 = make_inputs(0, rank_idx, m_check, hidden)
        idx_f8, w_f8 = make_routing('uniform', m_check, num_experts, num_topk, rank_idx, num_ranks)
        deep_gemm.mega_moe_pre_dispatch(
            x_f8, idx_f8, w_f8, fp8x8_buf.x, fp8x8_buf.x_sf, fp8x8_buf.topk_idx, fp8x8_buf.topk_weights,
            m_check, 32, 'fp8xfp8')
        y_f8 = torch.empty((m_check, hidden), dtype=torch.bfloat16, device='cuda')
        queried_f8_bm = deep_gemm.get_block_m_for_mega_moe(
            num_ranks, num_experts, num_max_tokens_per_rank, m_check, num_topk, 'fp8xfp8')
        dist.barrier()
        _, f8_configs = capture_configs(lambda: deep_gemm.fp8_fp4_mega_moe(
            y_f8, fp8_l1_weights, fp8_l2_weights, fp8x8_buf,
            shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
            recipe=(1, 1, 32), fast_math=bool(args.fast_math)))
        dist.barrier()
        assert torch.isfinite(y_f8).all(), f'[fp8xfp8 M={m_check}] non-finite output'
        assert len(f8_configs) > 0, f'[fp8xfp8 M={m_check}] rank {rank_idx}: expected non-empty PrintedConfig'
        for cfg in f8_configs:
            assert cfg.block_m == queried_f8_bm, \
                f'[fp8xfp8 M={m_check}] kernel BLOCK_M {cfg.block_m} != get_block_m_for_mega_moe {queried_f8_bm}'
            assert (not cfg.shared_l2_last and cfg.num_split_act_stages == 0 and not cfg.shared_sentinel and
                    not cfg.use_shared_sentinel and not cfg.early_dispatch and not cfg.sender_push), \
                f'[fp8xfp8 M={m_check}] decode optimization leaked into fp8xfp8 launch: {cfg}'
    dist.barrier()
    fp8x8_buf.destroy()
    dist_print('OK `fp8xfp8_isolation` (fp8xfp8 keeps all five decode optimizations off)', once_in_node=True)

    del fp8_l1_weights, fp8_l2_weights
    torch.cuda.empty_cache()

    if hidden <= 1024:
        gt64_local = 65
        gt64_experts = gt64_local * num_ranks
        gt64_max_tokens = max(128, align_up(math.ceil(80 * gt64_local / num_topk), 64))
        gt64_global = math.ceil(80 * gt64_experts / num_topk)

        def packed_fp4_gt64(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
            w = torch.randint(0, 120, (gt64_local, n, k // 2), dtype=torch.uint8, device='cuda', generator=generator)
            sf = torch.full((gt64_local, n, k // 32), 0.015625, device='cuda')
            return w.view(torch.int8), sf_layout(sf, n, k, (1, 32), gt64_local)

        gt64_l1, gt64_l2 = deep_gemm.transform_weights_for_mega_moe(
            packed_fp4_gt64(inter * 2, hidden), packed_fp4_gt64(hidden, inter), 'swiglu', mma_type)
        gt64_buf = deep_gemm.get_symm_buffer_for_mega_moe(
            group, gt64_experts, gt64_max_tokens, num_topk, hidden, inter,
            num_shared_experts=num_shared, mma_type=mma_type)
        gt64_buf.shared_l1_acts_sf.fill_(0x7f7f7f7f)
        m_gt64 = 64
        x_gt64 = make_inputs(0, rank_idx, m_gt64, hidden)
        idx_gt64, w_gt64 = make_routing('uniform', m_gt64, gt64_experts, num_topk, rank_idx, num_ranks)
        deep_gemm.mega_moe_pre_dispatch(
            x_gt64, idx_gt64, w_gt64, gt64_buf.x, gt64_buf.x_sf, gt64_buf.topk_idx, gt64_buf.topk_weights,
            m_gt64, 32, mma_type)
        y_gt64 = torch.empty((m_gt64, hidden), dtype=torch.bfloat16, device='cuda')
        dist.barrier()
        _, gt64_configs = capture_configs(lambda: deep_gemm.fp8_fp4_mega_moe(
            y_gt64, gt64_l1, gt64_l2, gt64_buf,
            shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
            global_num_tokens=gt64_global, recipe=(1, 1, 32), fast_math=bool(args.fast_math)))
        dist.barrier()
        assert torch.isfinite(y_gt64).all(), '[gt64_local_experts] non-finite output'
        assert len(gt64_configs) > 0, f'[gt64_local_experts] rank {rank_idx}: expected non-empty PrintedConfig'
        for cfg in gt64_configs:
            assert cfg.block_m == 128 and cfg.store_block_m_l1 == 32 and cfg.num_split_act_stages == 0, \
                f'[gt64_local_experts] >64 local experts (TMA pull) must keep 32-row L1 stores and unsplit ring: {cfg}'
        dist.barrier()
        gt64_buf.destroy()
        del gt64_l1, gt64_l2
        dist_print('OK `bm128_gt64_local_experts_isolation` (>64 local experts keeps TMA-pull BM=128 defaults)',
                   once_in_node=True)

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
