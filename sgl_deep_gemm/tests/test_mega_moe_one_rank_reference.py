# FP8xFP4 MegaMoE, one-rank group: outputs against a dequantized PyTorch reference.
#
# The invariant tests cannot see a consistently wrong slot (e.g. the right token with another slot's top-k weight);
# this one compares every row with the reference and checks that such a swap would fail it.
#
# Usage: python3 test_mega_moe_one_rank_reference.py [--simt-pull default|1|both]
#   `--simt-pull 1` forces the SIMT pull, and so the one-rank token masks (off by default on SM100 / SM103)

import argparse
import os
import socket
import tempfile

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.testing import calc_diff
from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
from deep_gemm.utils.dist import dist_print, init_dist
from deep_gemm.utils.math import cast_back_from_fp4, cast_back_from_fp8

HIDDEN = 1024
INTERMEDIATE_HIDDEN = 512
NUM_MAX_TOKENS = 512
SIZES = (1, 2, 5, 16, 33, 64, 65, 128, 129, 256)
# (experts of the group, top-k, routing pattern)
CASES = [(16, 8, 'uniform'), (112, 8, 'sparse'), (160, 4, 'high'), (4, 4, 'uniform'), (112, 16, 'uniform')]
# Per-row and whole-output `calc_diff` against the reference (FP8 rounding of the L1 output and the BF16 output remain)
ROW_TOL, ALL_TOL = 4e-3, 1e-3


def _situ(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * (25.0 * torch.tanh(up / 25.0))


def _swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def _cast_fp4(weights: torch.Tensor):
    # Returns the kernel's layout and the dequantized weights the reference multiplies by
    num_groups, n, k = weights.shape
    data = torch.empty((num_groups, n, k // 2), dtype=torch.int8, device='cuda')
    scale = torch.empty((num_groups, n, k // 32), dtype=torch.float, device='cuda')
    dequantized = torch.empty((num_groups, n, k), dtype=torch.float, device='cuda')
    for i in range(num_groups):
        data[i], scale[i] = per_token_cast_to_fp4(weights[i], use_ue8m0=True, gran_k=32)
        dequantized[i] = cast_back_from_fp4(data[i], scale[i], gran_k=32)
    return (data, deep_gemm.transform_sf_into_required_layout(scale, n, k, (1, 32), num_groups)), dequantized


def _route(pattern: str, num_tokens: int, num_experts: int, num_topk: int, g):
    scores = torch.rand((num_tokens, num_experts), device='cuda', generator=g)
    if pattern == 'high':
        scores[:, -max(num_topk, num_experts // 8):] += 1.0
    elif pattern == 'sparse':
        scores[:, torch.arange(num_experts, device='cuda') % 4 != 3] -= 1.0
    ids = scores.topk(num_topk, dim=-1).indices
    if num_tokens > 1 and num_topk > 1:
        ids[1, 0] = -1  # a padded slot
    return ids


def reference(x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, l1: torch.Tensor, l2: torch.Tensor,
              activation: str, post_expert_norm: bool = False, eps: float = 1e-6) -> torch.Tensor:
    """`x`: dequantized FP8 activations; `l1` / `l2`: dequantized `[E, N, K]` weights, L1 rows `[gate | up]`."""
    act_fn = _situ if activation == 'situ' else _swiglu
    y = torch.zeros((x.size(0), l2.size(1)), dtype=torch.float, device=x.device)
    for e in ids[ids >= 0].unique().tolist():
        token_idx, slot_idx = (ids == e).nonzero(as_tuple=True)
        h = x[token_idx] @ l1[e].T
        act = act_fn(*h.chunk(2, dim=-1))
        # The L2 GEMM reads per-32 UE8M0 FP8 activations
        act = cast_back_from_fp8(*per_token_cast_to_fp8(act, use_ue8m0=True, gran_k=32), gran_k=32)
        out = act @ l2[e].T
        if post_expert_norm:
            out = out.bfloat16().float()
            out = out * torch.rsqrt(out.square().mean(dim=-1, keepdim=True) + eps)
        y.index_add_(0, token_idx, out * weights[token_idx, slot_idx].unsqueeze(1))
    return y


def _check(y: torch.Tensor, ref: torch.Tensor, ids: torch.Tensor, tag: str):
    y, ref = y.float(), ref.float()
    routed = (ids >= 0).any(dim=1)
    assert torch.all(y[~routed] == 0), f'unrouted rows are not zero: {tag}'
    y, ref = y[routed].double(), ref[routed].double()
    row_diffs = 1 - 2 * (y * ref).sum(dim=1) / (y * y + ref * ref).sum(dim=1).clamp_min(1e-30)
    worst = float(row_diffs.max()) if row_diffs.numel() else 0.0
    whole = float(calc_diff(y, ref))
    assert worst < ROW_TOL and whole < ALL_TOL, f'differs from the reference: row {worst:.3g}, all {whole:.3g}, {tag}'
    return worst


def _run_case(group, num_experts: int, num_topk: int, pattern: str, activation: str):
    torch.manual_seed(num_experts * 31 + num_topk)
    l1_bf16 = torch.randn((num_experts, 2 * INTERMEDIATE_HIDDEN, HIDDEN), dtype=torch.bfloat16, device='cuda') / HIDDEN ** 0.5
    l2_bf16 = torch.randn((num_experts, HIDDEN, INTERMEDIATE_HIDDEN), dtype=torch.bfloat16, device='cuda') / INTERMEDIATE_HIDDEN ** 0.5
    (l1_q, l1_ref), (l2_q, l2_ref) = _cast_fp4(l1_bf16), _cast_fp4(l2_bf16)
    l1, l2 = deep_gemm.transform_weights_for_mega_moe(l1_q, l2_q, activation=activation)
    del l1_bf16, l2_bf16
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, NUM_MAX_TOKENS, num_topk, HIDDEN, INTERMEDIATE_HIDDEN, activation=activation)
    tag = f'{num_experts} experts, top-{num_topk}, {pattern}, {activation}'

    worst = 0.0
    for num_tokens in SIZES:
        g = torch.Generator(device='cuda').manual_seed(1000 + num_tokens)
        x = torch.randn((num_tokens, HIDDEN), dtype=torch.bfloat16, device='cuda', generator=g)
        ids = _route(pattern, num_tokens, num_experts, num_topk, g)
        # Distinct weights per slot, so that a slot mix-up moves the row
        weights = torch.rand((num_tokens, num_topk), device='cuda', generator=g) + 0.1
        control = (ids[0] >= 0).nonzero().flatten()[:2].tolist() if num_topk > 1 else []
        if len(control) == 2:
            weights[0, control[0]], weights[0, control[1]] = 0.2, 1.0
        x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        buffer.x[:num_tokens].copy_(x_fp8)
        buffer.x_sf[:num_tokens].copy_(x_sf)
        buffer.topk_idx[:num_tokens].copy_(ids)
        buffer.topk_weights[:num_tokens].copy_(weights)
        y = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_fp4_mega_moe(y, l1, l2, buffer, activation=activation)
        torch.cuda.synchronize()

        x_ref = cast_back_from_fp8(x_fp8, x_sf, gran_k=32, use_packed_ue8m0=True)
        ref = reference(x_ref, ids, weights, l1_ref, l2_ref, activation)
        worst = max(worst, _check(y, ref, ids, f'{num_tokens} tokens, {tag}'))

        # Negative control: the same check fails when token 0's two slots swap their weights
        if len(control) == 2:
            a, b = control
            swapped = weights.clone()
            swapped[0, a], swapped[0, b] = weights[0, b], weights[0, a]
            bad = reference(x_ref, ids, swapped, l1_ref, l2_ref, activation)
            assert calc_diff(y[0].float(), bad[0]) > ROW_TOL, f'the check cannot see a slot swap: {tag}'
    buffer.destroy()
    return worst


def _run_post_norm_case(group, num_experts: int = 16, num_topk: int = 8):
    # One-rank calls of at most 64 tokens over 16 experts count locally, where the post-norm sum of squares is
    # zeroed before the dispatch grid sync
    torch.manual_seed(7)
    l1_bf16 = torch.randn((num_experts, 2 * INTERMEDIATE_HIDDEN, HIDDEN), dtype=torch.bfloat16, device='cuda') / HIDDEN ** 0.5
    l2_bf16 = torch.randn((num_experts, HIDDEN, INTERMEDIATE_HIDDEN), dtype=torch.bfloat16, device='cuda') / INTERMEDIATE_HIDDEN ** 0.5
    (l1_q, l1_ref), (l2_q, l2_ref) = _cast_fp4(l1_bf16), _cast_fp4(l2_bf16)
    l1, l2 = deep_gemm.transform_weights_for_mega_moe(l1_q, l2_q, activation='situ')
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, NUM_MAX_TOKENS, num_topk, HIDDEN, INTERMEDIATE_HIDDEN, activation='situ')
    worst = 0.0
    for repeat in range(3):
        for num_tokens in (1, 2, 5, 16, 33, 64, 65, 128):
            g = torch.Generator(device='cuda').manual_seed(2000 + num_tokens)
            x = torch.randn((num_tokens, HIDDEN), dtype=torch.bfloat16, device='cuda', generator=g)
            ids = _route('uniform', num_tokens, num_experts, num_topk, g)
            weights = torch.rand((num_tokens, num_topk), device='cuda', generator=g) + 0.1
            x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            buffer.x[:num_tokens].copy_(x_fp8)
            buffer.x_sf[:num_tokens].copy_(x_sf)
            buffer.topk_idx[:num_tokens].copy_(ids)
            buffer.topk_weights[:num_tokens].copy_(weights)
            y = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device='cuda')
            deep_gemm.fp8_fp4_mega_moe(y, l1, l2, buffer, activation='situ',
                                       post_expert_norm=True, post_expert_norm_eps=1e-6)
            torch.cuda.synchronize()
            x_ref = cast_back_from_fp8(x_fp8, x_sf, gran_k=32, use_packed_ue8m0=True)
            ref = reference(x_ref, ids, weights, l1_ref, l2_ref, 'situ', post_expert_norm=True)
            worst = max(worst, _check(y, ref, ids, f'post-expert norm, {num_tokens} tokens, repeat {repeat}'))
    buffer.destroy()
    return worst


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    jit_cache = tempfile.TemporaryDirectory(prefix='deep-gemm-one-rank-reference-')
    os.environ['DG_JIT_CACHE_DIR'] = jit_cache.name
    if 'MASTER_PORT' not in os.environ:
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            os.environ['MASTER_PORT'] = str(s.getsockname()[1])
    _, num_ranks, group = init_dist(local_rank, num_local_ranks)
    assert num_ranks == 1
    os.environ['DG_COMM_KERNEL_DEBUG'] = '0'
    pull = 'SIMT pull' if os.environ.get('DG_MEGA_MOE_SIMT_PULL') == '1' else 'arch-default pull'

    for activation, cases in (('situ', CASES), ('swiglu', CASES[:1])):
        for num_experts, num_topk, pattern in cases:
            worst = _run_case(group, num_experts, num_topk, pattern, activation)
            dist_print(f'{pull}: {num_experts} experts, top-{num_topk}, {pattern}, {activation}: '
                       f'matches the reference (worst row diff {worst:.2e})', once_in_node=True)
    worst = _run_post_norm_case(group)
    dist_print(f'{pull}: post-expert norm matches the reference (worst row diff {worst:.2e})', once_in_node=True)
    dist.destroy_process_group()
    jit_cache.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # `default`: the arch's choice; `1`: force the SIMT pull (and so the token masks) where the arch does not take it
    parser.add_argument('--simt-pull', choices=('default', '1', 'both'), default='both')
    parsed_args = parser.parse_args()
    for value in (('default', '1') if parsed_args.simt_pull == 'both' else (parsed_args.simt_pull,)):
        os.environ.pop('DG_MEGA_MOE_SIMT_PULL', None)
        if value == '1':
            os.environ['DG_MEGA_MOE_SIMT_PULL'] = '1'
        torch.multiprocessing.spawn(test, args=(1, parsed_args), nprocs=1)
