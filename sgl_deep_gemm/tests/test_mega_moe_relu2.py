"""EP parity for ReLU2, per-expert post-norm gains, and a gated sentinel."""

import argparse
import os

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.utils.dist import init_dist
from generators import reset_seed
from utils import convert_to_fp8


def diagonal_weights(experts, hidden, intermediate, rank, mma_type, activation):
    lane = torch.arange(hidden, device="cuda")
    channel = lane + intermediate - hidden
    gated = activation == "swiglu"
    w1 = torch.zeros((experts, intermediate * (2 if gated else 1), hidden // 2),
                     dtype=torch.int8, device="cuda")
    w2 = torch.zeros((experts, hidden, intermediate // 2), dtype=torch.int8, device="cuda")
    for expert in range(experts):
        expert_id = rank * experts + expert
        sign = 10 if expert_id % 2 else 2
        w1[expert, channel, lane // 2] = (sign << (4 * (lane % 2))).to(torch.int8)
        if gated:
            w1[expert, intermediate + channel, lane // 2] = (2 << (4 * (lane % 2))).to(torch.int8)
        w2[expert, lane, channel // 2] = (sign << (4 * (channel % 2))).to(torch.int8)

    def with_scales(w):
        groups, n, half_k = w.shape
        k = half_k * 2
        sf = torch.ones((groups, n, k // 32), device="cuda")
        pair = w, deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), groups)
        return convert_to_fp8(pair) if mma_type == "fp8xfp8" else pair

    raw = with_scales(w1), with_scales(w2)
    transformed = deep_gemm.transform_weights_for_mega_moe(*raw, mma_type=mma_type, activation=activation)
    if not gated:
        assert all(before[0].data_ptr() == after[0].data_ptr() for before, after in zip(raw, transformed))
    return transformed


def gains(expert_ids, hidden):
    channel = torch.arange(hidden, device=expert_ids.device)
    levels = torch.tensor([0., .05, -.25, 1., -4., 20.], device=expert_ids.device)
    weight = levels[(expert_ids[..., None] + channel) % levels.numel()]
    weight[..., :128] = 0
    return weight


def reference(x, ids, weights, activation, post_norm, shared_gain=None):
    # Signed unit diagonals give both GEMMs analytically, independent of MegaMoE.
    total = torch.zeros_like(x, dtype=torch.float)
    for slot in range(ids.shape[1]):
        expert = ids[:, slot]
        sign = torch.where(expert[:, None] % 2 == 0, 1., -1.)
        gate = x * sign
        act = torch.relu(gate).square() if activation == "relu2" else gate.sigmoid() * gate * x
        if not post_norm:
            act *= weights[:, slot, None]
        blocks = act.reshape(x.shape[0], -1, 32)
        scale = (blocks.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30).log2().ceil().exp2()
        dequant = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(x)
        out = dequant * sign
        if post_norm:
            out = out * (out.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            g = shared_gain[None, :] if shared_gain is not None else gains(expert, x.shape[1])
            out = out * g * weights[:, slot, None]
        else:
            out = out.bfloat16().float()
        total += torch.where(expert[:, None] >= 0, out, 0.)
    return total.bfloat16()


def check(out, want, fp8_combine, name):
    got, ref = out.float().flatten(), want.float().flatten()
    cosine = torch.nn.functional.cosine_similarity(got, ref, dim=0)
    rel_l2 = (got - ref).norm() / ref.norm().clamp_min(1e-12)
    cos_min = 0.995 if fp8_combine else 0.999
    rel_l2_max = 0.05 if fp8_combine else 0.025
    passed = torch.isfinite(got).all() & (cosine >= cos_min) & (rel_l2 <= rel_l2_max)
    passed &= (out[::7] == 0).all()
    flag = passed.int()
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    assert flag.item(), f"{name}: cosine={cosine.item():.6f} rel_l2={rel_l2.item():.6f}"


def run_case(rank, world, group, args, mma_type, fp8_combine, activation):
    os.environ["DG_USE_FP8_COMBINE"] = str(int(fp8_combine))
    experts = 4 * world
    buf = deep_gemm.mega.SymmBuffer(
        group, experts, args.rows, 4, args.hidden, args.intermediate,
        mma_type=mma_type, activation=activation, gather_output=(mma_type == "fp8xfp4"),
    )
    try:
        w1, w2 = diagonal_weights(4, args.hidden, args.intermediate, rank, mma_type, activation)
        r = torch.arange(args.rows, device="cuda")[:, None]
        c = torch.arange(args.hidden, device="cuda")[None, :]
        levels = torch.tensor([-2., -1., 0., .5, 1., 2., 4., 6.], device="cuda")
        # Each 32-column group has a distinct scale, exposing SF byte-order errors.
        x = levels[(r + c + rank) % levels.numel()] * (2. ** ((c // 32) % 4))
        x[:, :32] = 0
        slots = torch.arange(4, device="cuda")[None, :]
        ids = (((slots + rank) % world) * 4 + (r + slots) % 4).int()
        ids[::7] = -1
        ids[1::3, 2::2] = -1
        weights = (.125 + slots * .0625).expand(args.rows, -1).contiguous()
        local_gain = gains(torch.arange(rank * 4, (rank + 1) * 4, device="cuda"), args.hidden)
        q, sf = per_token_cast_to_fp8(x.bfloat16(), True, gran_k=32, use_packed_ue8m0=True)
        buf.x[:args.rows].view(torch.uint8).copy_(q.view(torch.uint8))
        buf.x_sf[:args.rows].copy_(sf)
        buf.topk_idx[:args.rows].copy_(ids)
        buf.topk_weights[:args.rows].copy_(weights)
        for post_norm in ((False, True) if activation == "relu2" else (False,)):
            want = reference(x, ids, weights, activation, post_norm)
            out = torch.empty_like(want)
            deep_gemm.fp8_fp4_mega_moe(
                out, w1, w2, buf, recipe=(1, 1, 32), fast_math=False,
                post_expert_norm=post_norm,
                post_expert_norm_weight=local_gain if post_norm else None,
            )
            torch.cuda.synchronize()
            name = f"{activation} {mma_type} fp8_combine={fp8_combine} post_norm={post_norm}"
            check(out, want, fp8_combine, name)
            if rank == 0:
                print(f"PASS {name}", flush=True)
        # Verify broadcast_y (BF16 rank-outer & FP8 staged broadcast) and post-norm:
        # BF16 combine uses shared 1D gain (exercises multi-chunk kFusedPostNormPartials when hidden > 2048);
        # FP8 combine uses per-expert 2D gain (required by kFusedPostNormPartials with FP8 combine).
        if mma_type == "fp8xfp4":
            shared_gain = gains(torch.tensor(0, device="cuda"), args.hidden)
            for post_norm in ((False, True) if activation == "relu2" else (False,)):
                use_shared = post_norm and not fp8_combine
                norm_weight = (shared_gain if use_shared else local_gain) if post_norm else None
                want = reference(x, ids, weights, activation, post_norm,
                                 shared_gain=shared_gain if use_shared else None)
                gathered_want = [torch.empty_like(want) for _ in range(world)]
                dist.all_gather(gathered_want, want, group=group)
                out = buf.gathered_y[:world * args.rows]
                out.fill_(float("nan"))
                # Barrier before launch so peer NVLink writes cannot race with another rank's NaN fill
                torch.cuda.synchronize()
                dist.barrier(group)
                deep_gemm.fp8_fp4_mega_moe(
                    out, w1, w2, buf, recipe=(1, 1, 32), fast_math=False,
                    post_expert_norm=post_norm,
                    post_expert_norm_weight=norm_weight,
                    broadcast_y=True,
                )
                torch.cuda.synchronize()
                tag = "shared" if use_shared else "per_expert"
                name = f"{activation} {mma_type} fp8_combine={fp8_combine} broadcast_y=True post_norm={post_norm}({tag})"
                for peer in range(world):
                    check(out[peer * args.rows:(peer + 1) * args.rows], gathered_want[peer], fp8_combine, name)
                if rank == 0:
                    print(f"PASS {name}", flush=True)
        dist.barrier()
    finally:
        buf.destroy()
    for attr in ("handle", "buffer", "group", "x", "x_sf", "topk_idx", "topk_weights",
                 "shared_l1_acts", "shared_l1_acts_sf", "shared_l2_acts", "shared_l2_acts_sf",
                 "l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf", "x_scales", "gathered_y"):
        assert getattr(buf, attr) is None, f"SymmBuffer.destroy() retained {attr}"


def test(local_rank, num_local_ranks, args):
    rank, world, group = init_dist(local_rank, num_local_ranks)
    previous = os.environ.get("DG_USE_FP8_COMBINE")
    try:
        reset_seed(rank)
        for fp8_combine in (False, True):
            for mma_type in ("fp8xfp4", "fp8xfp8"):
                run_case(rank, world, group, args, mma_type, fp8_combine, "relu2")
            run_case(rank, world, group, args, "fp8xfp4", fp8_combine, "swiglu")
    finally:
        if previous is None:
            os.environ.pop("DG_USE_FP8_COMBINE", None)
        else:
            os.environ["DG_USE_FP8_COMBINE"] = previous
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-processes", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--intermediate", type=int, default=1280)
    parser.add_argument("--rows", type=int, default=37)
    args = parser.parse_args()
    assert args.num_processes > 0 and args.rows > 1
    assert args.hidden > 0 and args.hidden % 512 == 0
    assert args.intermediate >= args.hidden and args.intermediate % 256 == 0
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
