"""Bit-exact EP check of the routed FP8 x MXFP4 MegaMoE PowLU-3.5 path."""

import argparse
import sys

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.utils.dist import init_dist


def diagonal_weights(experts, hidden, intermediate, rank):
    # Route through the last H intermediate channels, including tiles above 4096.
    lane = torch.arange(hidden, device="cuda")
    channel = lane + intermediate - hidden
    w13 = torch.zeros((experts, 2 * intermediate, hidden // 2), dtype=torch.int8, device="cuda")
    w2 = torch.zeros((experts, hidden, intermediate // 2), dtype=torch.int8, device="cuda")
    for expert in range(experts):
        expert_id = rank * experts + expert
        gate = 10 if expert_id % 2 else 2  # E2M1: -1 and +1
        down = 10 if (expert_id // 2) % 2 else 2
        w13[expert, channel, lane // 2] = (gate << (4 * (lane % 2))).to(torch.int8)
        w13[expert, intermediate + channel, lane // 2] = (2 << (4 * (lane % 2))).to(torch.int8)
        w2[expert, lane, channel // 2] = (down << (4 * (channel % 2))).to(torch.int8)

    def with_scales(w):
        groups, n, half_k = w.shape
        k = 2 * half_k
        sf = torch.ones((groups, n, k // 32), device="cuda")
        return w, deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), groups)

    return deep_gemm.transform_weights_for_mega_moe(with_scales(w13), with_scales(w2), activation="powlu_3p5")


def reference(x, ids, weights, limit):
    # Diagonal unit weights give the exact two GEMM outputs analytically.
    total = torch.zeros_like(x, dtype=torch.float)
    for slot in range(ids.shape[1]):
        expert = ids[:, slot, None]
        gate = torch.where(expert % 2 == 0, x, -x)
        pos = torch.where(gate > 0, gate, 1.)
        numerator = torch.where(gate > 0, ((3.5 / (pos.sqrt() + 1)) * pos.log()).exp(), gate)
        y = numerator / (1 + (-gate).exp())
        up = x
        if limit is not None:
            y = y.clamp(max=limit)
            up = up.clamp(-limit, limit)
        groups = (y * up).bfloat16().float().reshape(x.shape[0], -1, 32)
        scale = (groups.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30).log2().ceil().exp2()
        dequant = ((groups / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(x)
        down = torch.where((expert // 2) % 2 == 0, dequant, -dequant).bfloat16().float()
        total += torch.where(expert >= 0, down * weights[:, slot, None], 0.)
    return total.bfloat16()


def check(out, want, name):
    # All ranks finish the collective and report mismatches before any rank exits.
    mismatch = (out != want).sum()
    dist.all_reduce(mismatch)
    assert mismatch.item() == 0, \
        f"{name}: mismatches={mismatch.item()} local_max={(out.float() - want.float()).abs().max().item()}"


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, world, group = init_dist(local_rank, num_local_ranks)
    local_experts = args.experts // world
    buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, args.experts, args.rows, 8, args.hidden, args.intermediate, activation="powlu_3p5"
    )
    w13, w2 = diagonal_weights(local_experts, args.hidden, args.intermediate, rank)
    r = torch.arange(args.rows, device="cuda")[:, None]
    c = torch.arange(args.hidden, device="cuda")[None, :]
    levels = torch.tensor([-8., -4., -1., 0., .5, 1., 2., 6.], device="cuda")

    def make_x(offset):
        x = levels[(r + c + rank + offset) % levels.numel()]
        x[:, :32] = 0
        return x

    x = make_x(0)
    q, sf = per_token_cast_to_fp8(x.bfloat16(), True, gran_k=32, use_packed_ue8m0=True)
    slots = torch.arange(8, device="cuda")[None, :]
    ids = ((slots + rank) % world) * local_experts + ((r + slots + rank) % local_experts)
    ids[::7] = -1
    ids[1::3, 2::2] = -1
    weights = (.01731 + slots * .02813 + (r % 3) * .002).expand_as(ids).contiguous()

    for invalid, expected in (({"activation": "swiglu"}, "does not match buffer"),
                              ({"fast_math": True}, "requires fast_math=False")):
        out = torch.empty((args.rows, args.hidden), dtype=torch.bfloat16, device="cuda")
        try:
            deep_gemm.fp8_fp4_mega_moe(out, w13, w2, buf, **invalid)
        except ValueError as exc:
            assert expected in str(exc), str(exc)
        else:
            raise AssertionError(f"Unexpectedly accepted {invalid}")

    # Host-written inputs; in the clamped case rank 0 submits one all-masked row
    for limit, idle in ((None, False), (1.75, True)):
        routes = ids.clone()
        if idle and rank == 0 and world > 1:
            routes.fill_(-1)
        buf.x[:args.rows].view(torch.uint8).copy_(q.view(torch.uint8))
        buf.x_sf[:args.rows].copy_(sf)
        buf.topk_idx[:args.rows].copy_(routes)
        buf.topk_weights[:args.rows].copy_(weights)
        n = 1 if idle and rank == 0 and world > 1 else args.rows
        want = reference(x[:n], routes[:n], weights[:n], limit)
        out = torch.empty_like(want)
        # Omitting `activation` and `fast_math` must still select the buffer's PowLU kernel
        deep_gemm.fp8_fp4_mega_moe(out, w13, w2, buf, activation_clamp=limit)
        check(out, want, f"host clamp={limit} idle_source={idle}")

    # Fused pre-dispatch releasing a PDL launch on a lowered SM budget. Alternating inputs
    # and routes make a launch that read the previous iteration's inputs mismatch.
    old_pdl, old_sms = deep_gemm.get_pdl(), deep_gemm.get_num_sms()
    deep_gemm.set_pdl(True)
    deep_gemm.set_num_sms(args.num_sms or (old_sms * 3 // 4) & ~1)
    n = max(1, args.rows - 4 * rank)
    cases = []
    for offset, shift in ((0, 0), (3, 1)):
        x_i = make_x(offset)[:n]
        routes = torch.where(ids >= 0, (ids + shift) % args.experts, ids)[:n].contiguous()
        cases.append((x_i.bfloat16(), routes, reference(x_i, routes, weights[:n], 1.75)))
    for i in range(args.num_pdl_iters):
        x_i, routes, want = cases[i % 2]
        deep_gemm.mega_moe_pre_dispatch(x_i, routes.int(), weights[:n].contiguous(),
                                        buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
                                        num_tokens=n, group_size=32)
        out = torch.empty_like(want)
        deep_gemm.fp8_fp4_mega_moe(out, w13, w2, buf, activation_clamp=1.75)
        check(out, want, f"pdl iter={i} num_sms={deep_gemm.get_num_sms()}")
    deep_gemm.set_pdl(old_pdl)
    deep_gemm.set_num_sms(old_sms)

    if rank == 0:
        print(f"PASS ranks={world} E={args.experts} H={args.hidden} I={args.intermediate} rows={args.rows} "
              f"pdl_iters={args.num_pdl_iters}", flush=True)
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--experts", type=int, default=768)
    parser.add_argument("--hidden", type=int, default=3584)
    parser.add_argument("--intermediate", type=int, default=5120)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--num-sms", type=int, default=0, help="SM budget for the PDL case (0: 3/4 of the device)")
    parser.add_argument("--num-pdl-iters", type=int, default=16)
    args = parser.parse_args()
    assert args.experts % args.num_processes == 0 and args.experts >= 8
    assert args.intermediate >= args.hidden and args.hidden % 128 == args.intermediate % 128 == 0
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
    sys.exit(0)
