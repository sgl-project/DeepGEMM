"""Non-gated clamped ReLU2 MegaMoE with NVFP4 activations and weights (W4A4).

Two parts:
  - a CPU check of the W1 row permutation `transform_weights_for_mega_moe(..., relu2_row_perm='B')` (layout contract only);
  - an EP check of the kernel against a torch emulation of the whole layer: NVFP4 dequantized operands, per-token input
    scales, clamped ReLU2 `(L * tanh(relu(x) / L)) ^ 2`, the router weight applied before the L1 output is re-quantized to
    NVFP4 (one e4m3 scale per 16 hidden units), then the L2 GEMM. A control with unpermuted W1 rows must fail the check.
"""

import argparse
import os

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.mega import _relu2_lane_to_unit, _relu2_permute_rows, _transpose_sf_for_utccp
from deep_gemm.utils import cast_to_ue4m3, per_token_cast_to_nvfp4, transform_ue4m3_sf_into_required_layout
from deep_gemm.utils.dist import init_dist
from deep_gemm.utils.math import _dequantize_from_fp4_e2m1, _quantize_to_fp4_e2m1
from generators import reset_seed

GRAN_K = 16
CLAMP = 4.0


def check_row_perm():
    # Lane `r + 8 * s` of a 32-row group holds natural unit `4 * r + s`
    lane_to_unit = _relu2_lane_to_unit('B')
    assert lane_to_unit == [4 * (lane % 8) + lane // 8 for lane in range(32)]
    assert sorted(lane_to_unit) == list(range(32))

    gen = torch.Generator().manual_seed(0)
    experts, n1, k, hidden = 2, 256, 128, 128
    w1 = torch.randint(0, 256, (experts, n1, k // 2), generator=gen, dtype=torch.uint8)
    s1 = torch.randint(-2 ** 31, 2 ** 31 - 1, (experts, n1, k // 64), generator=gen, dtype=torch.int32)
    w2 = torch.randint(0, 256, (experts, hidden, n1 // 2), generator=gen, dtype=torch.uint8)
    s2 = torch.randint(-2 ** 31, 2 ** 31 - 1, (experts, hidden, n1 // 64), generator=gen, dtype=torch.int32)

    # Rows move inside their group of 32: new row L is old row `lane_to_unit[L]`, for weights, SFs and 2D inputs
    for tensor in (w1, s1):
        permuted = _relu2_permute_rows(tensor, 'B')
        assert permuted.dtype == tensor.dtype and permuted.shape == tensor.shape
        for group in range(n1 // 32):
            for lane in range(32):
                assert torch.equal(permuted[:, group * 32 + lane], tensor[:, group * 32 + lane_to_unit[lane]])
        assert torch.equal(_relu2_permute_rows(tensor[0], 'B'), permuted[0])

    # L1 weights and SFs are permuted (SFs then UTCCP-transposed); L2 only transposes its SFs
    (tw1, ts1), (tw2, ts2) = deep_gemm.transform_weights_for_mega_moe(
        (w1, s1), (w2, s2), activation='relu2', mma_type='nvfp4xnvfp4', relu2_row_perm='B')
    assert torch.equal(tw1, _relu2_permute_rows(w1, 'B'))
    assert torch.equal(ts1, _transpose_sf_for_utccp(_relu2_permute_rows(s1, 'B')))
    assert torch.equal(tw2, w2) and torch.equal(ts2, _transpose_sf_for_utccp(s2))

    # Existing relu2 path is untouched, and the permutation is refused where it does not apply
    (rw1, rs1), _ = deep_gemm.transform_weights_for_mega_moe((w1, s1), (w2, s2), activation='relu2', mma_type='fp8xfp4')
    assert torch.equal(rw1, w1) and torch.equal(rs1, _transpose_sf_for_utccp(s1))
    for kwargs in (dict(activation='relu2', mma_type='nvfp4xnvfp4'),
                   dict(activation='relu2', mma_type='fp8xfp4', relu2_row_perm='B'),
                   dict(activation='swiglu', mma_type='nvfp4xnvfp4', relu2_row_perm='B'),
                   dict(activation='relu2', mma_type='nvfp4xnvfp4', relu2_row_perm='C')):
        try:
            deep_gemm.transform_weights_for_mega_moe((w1, s1), (w2, s2), **kwargs)
        except AssertionError:
            continue
        raise RuntimeError(f'not refused: {kwargs}')
    print('PASS relu2 row permutation', flush=True)


def dequantize_nvfp4(packed, sf):
    """FP4 bytes `[..., K / 2]` (low nibble first) with float SFs `[..., K / 16]` -> float `[..., K]`."""
    raw = packed.view(torch.uint8)
    values = torch.stack([_dequantize_from_fp4_e2m1(raw & 0x0F), _dequantize_from_fp4_e2m1(raw >> 4)], dim=-1)
    return values.reshape(*packed.shape[:-1], -1) * sf.repeat_interleave(GRAN_K, dim=-1)


def quantize_weights(w):
    """`w` is (E, N, K) BF16 -> (packed FP4 bytes, int32-packed e4m3 SFs in the kernel layout, dequantized float weights)."""
    num_groups, n, k = w.shape
    packed = torch.empty((num_groups, n, k // 2), dtype=torch.int8, device=w.device)
    sf = torch.empty((num_groups, n, k // GRAN_K), dtype=torch.float, device=w.device)
    for i in range(num_groups):
        packed[i], sf[i] = per_token_cast_to_nvfp4(w[i], gran_k=GRAN_K)
    return packed, transform_ue4m3_sf_into_required_layout(sf, n), dequantize_nvfp4(packed, sf)


def quantize_activations(a):
    """The L1 output re-quantization: one e4m3 scale (amax / 6) per 16 hidden units, round-to-nearest E2M1."""
    blocks = a.reshape(a.shape[0], -1, GRAN_K)
    sf = cast_to_ue4m3(blocks.abs().amax(-1) / 6.0)
    inv = torch.where(sf > 0, 1.0 / sf, torch.zeros_like(sf))
    codes = _quantize_to_fp4_e2m1(blocks * inv.unsqueeze(-1))
    return (_dequantize_from_fp4_e2m1(codes) * sf.unsqueeze(-1)).reshape(a.shape)


def reference(x_dequant, x_scales, ids, weights, w1_dequant, w2_dequant, clamp):
    y = torch.zeros_like(x_dequant)
    for expert in range(w1_dequant.shape[0]):
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        h = (x_dequant[rows] @ w1_dequant[expert].T) * x_scales[rows, None]
        act = (clamp * torch.tanh(torch.relu(h) / clamp)).square() * weights[rows, slots].unsqueeze(-1)
        y.index_add_(0, rows, quantize_activations(act) @ w2_dequant[expert].T)
    return y.bfloat16()


def check(out, want, name, expect_fail=False):
    got, ref = out.float().flatten(), want.float().flatten()
    cosine = torch.nn.functional.cosine_similarity(got, ref, dim=0)
    rel_l2 = (got - ref).norm() / ref.norm().clamp_min(1e-12)
    passed = bool(torch.isfinite(got).all() & (cosine >= 0.999) & (rel_l2 <= 0.025))
    flag = torch.tensor(int(passed), device='cuda')
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    passed = bool(flag.item())
    assert passed != expect_fail, f'{name}: cosine={cosine.item():.6f} rel_l2={rel_l2.item():.6f}'
    return cosine.item(), rel_l2.item()


def test(local_rank, num_local_ranks, args):
    rank, world, group = init_dist(local_rank, num_local_ranks)
    reset_seed(rank)
    experts_per_rank, topk, hidden, inter, rows = 4, 4, args.hidden, args.intermediate, args.rows
    num_experts = experts_per_rank * world
    buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, rows, topk, hidden, inter, mma_type='nvfp4xnvfp4', activation='relu2')
    try:
        # Every rank draws all experts from one seed, so the reference covers remote experts too
        generator = torch.Generator(device='cuda').manual_seed(7)
        w1_all = torch.randn((num_experts, inter, hidden), generator=generator, device='cuda').bfloat16() * 0.1
        w2_all = torch.randn((num_experts, hidden, inter), generator=generator, device='cuda').bfloat16() * 0.05
        p1, s1, d1 = quantize_weights(w1_all)
        p2, s2, d2 = quantize_weights(w2_all)
        local = slice(rank * experts_per_rank, (rank + 1) * experts_per_rank)
        weights_mega = deep_gemm.transform_weights_for_mega_moe(
            (p1[local], s1[local]), (p2[local], s2[local]), activation='relu2', mma_type='nvfp4xnvfp4', relu2_row_perm='B')
        # Control: unpermuted W1 rows (only the SF transpose) must break the result
        weights_wrong = ((p1[local], _transpose_sf_for_utccp(s1[local])), weights_mega[1])

        x = torch.randn((rows, hidden), device='cuda').bfloat16()
        x_packed, x_sf = per_token_cast_to_nvfp4(x, gran_k=GRAN_K, use_packed_ue4m3=True)
        x_dequant = dequantize_nvfp4(*per_token_cast_to_nvfp4(x, gran_k=GRAN_K))
        x_scales = torch.rand(rows, device='cuda') + 0.5
        scores = torch.randn((rows, num_experts), device='cuda')
        topk_weights, topk_idx = torch.topk(scores, topk, dim=-1)
        topk_weights = torch.softmax(topk_weights, dim=-1)
        topk_idx = topk_idx.int()
        topk_idx[::7] = -1
        topk_weights[::7] = 0
        want = reference(x_dequant, x_scales, topk_idx, topk_weights, d1, d2, CLAMP)

        def run(weights):
            buf.x[:rows].copy_(x_packed)
            buf.x_sf[:rows].copy_(x_sf)
            buf.x_scales[:rows].copy_(x_scales)
            buf.topk_idx[:rows].copy_(topk_idx)
            buf.topk_weights[:rows].copy_(topk_weights)
            y = torch.empty((rows, hidden), dtype=torch.bfloat16, device='cuda')
            deep_gemm.fp8_fp4_mega_moe(
                y, weights[0], weights[1], buf, recipe=(1, 1, GRAN_K), activation='relu2', activation_clamp=CLAMP,
                fast_math=True, use_x_scales=True, relu2_scale_mech='B')
            torch.cuda.synchronize()
            return y

        cosine, rel_l2 = check(run(weights_mega), want, 'relu2 nvfp4')
        if rank == 0:
            print(f'PASS relu2 nvfp4 (cosine {cosine:.6f}, rel_l2 {rel_l2:.5f})', flush=True)
        check(run(weights_wrong), want, 'relu2 nvfp4 with unpermuted W1 rows', expect_fail=True)
        if rank == 0:
            print('PASS relu2 nvfp4 control: unpermuted W1 rows fail', flush=True)
        dist.barrier()
    finally:
        buf.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-processes', type=int, default=2)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--intermediate', type=int, default=1536)
    parser.add_argument('--rows', type=int, default=37)
    args = parser.parse_args()
    assert args.hidden % 512 == 0 and args.intermediate % 256 == 0 and args.rows > 1
    check_row_perm()
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
