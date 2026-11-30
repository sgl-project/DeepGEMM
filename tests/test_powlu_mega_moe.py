"""Run with torchrun --standalone --nproc-per-node=8 test_powlu_mega_moe.py."""

import argparse
import os
import statistics

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8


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
    # Torch computes activations, quantization and combine independently of MegaMoE.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=768)
    parser.add_argument("--hidden", type=int, default=3584)
    parser.add_argument("--intermediate", type=int, default=5120)
    parser.add_argument("--rows", type=int, default=32)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert args.experts % world == 0 and args.experts >= 8
    assert args.intermediate >= args.hidden and args.hidden % 128 == args.intermediate % 128 == 0
    local_experts = args.experts // world
    group = dist.group.WORLD
    buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, args.experts, args.rows, 8, args.hidden, args.intermediate, activation="powlu_3p5"
    )
    w13, w2 = diagonal_weights(local_experts, args.hidden, args.intermediate, rank)
    r = torch.arange(args.rows, device="cuda")[:, None]
    c = torch.arange(args.hidden, device="cuda")[None, :]
    levels = torch.tensor([-8., -4., -1., 0., .5, 1., 2., 6.], device="cuda")
    x = levels[(r + c + rank) % levels.numel()]
    x[:, :32] = 0
    q, sf = per_token_cast_to_fp8(x.bfloat16(), True, gran_k=32, use_packed_ue8m0=True)
    slots = torch.arange(8, device="cuda")[None, :]
    ids = ((slots + rank) % world) * local_experts + ((r + slots + rank) % local_experts)
    weights = (.01731 + slots * .02813 + (r % 3) * .002).expand_as(ids).contiguous()

    for limit, idle in ((None, False), (1.75, True)):
        routes = ids.clone()
        routes[::7] = -1
        routes[1::3, 2::2] = -1
        if idle and rank == 0 and world > 1:
            routes.fill_(-1)
        buf.x[:args.rows].view(torch.uint8).copy_(q.view(torch.uint8))
        buf.x_sf[:args.rows].copy_(sf)
        buf.topk_idx[:args.rows].copy_(routes)
        buf.topk_weights[:args.rows].copy_(weights)
        submitted_rows = 1 if idle and rank == 0 and world > 1 else args.rows
        want = reference(x[:submitted_rows], routes[:submitted_rows], weights[:submitted_rows], limit)
        out = torch.empty_like(want)

        def run():
            # Omitting both arguments must still select the buffer's PowLU kernel.
            deep_gemm.fp8_fp4_mega_moe(out, w13, w2, buf, activation_clamp=limit)

        for invalid, expected in (({"activation": "swiglu"}, "does not match buffer"),
                                  ({"fast_math": True}, "requires fast_math=False")):
            try:
                deep_gemm.fp8_fp4_mega_moe(out, w13, w2, buf, **invalid)
            except ValueError as exc:
                assert expected in str(exc), str(exc)
            else:
                raise AssertionError(f"Unexpectedly accepted {invalid}")
        run()
        # All ranks finish the collective and report mismatches before any rank exits.
        mismatch = (out != want).sum()
        dist.all_reduce(mismatch)
        if mismatch.item():
            if world == 1:
                print("buffer", buf.x.dtype, "input", x[2, 32:40].tolist(),
                      "routes", routes[2].tolist(), "result", out[2, 32:40].tolist(),
                      "reference", want[2, 32:40].tolist(), flush=True)
                for probe_slot in (0, 1):
                    probe_ids = torch.full_like(routes, -1)
                    probe_ids[:, 0] = probe_slot
                    ones = torch.ones_like(weights)
                    buf.topk_idx[:args.rows].copy_(probe_ids)
                    buf.topk_weights[:args.rows].copy_(ones)
                    run()
                    expected = reference(x, probe_ids, ones, limit)
                    print("expert", probe_slot, "out", out[2, 32:40].tolist(),
                          "expected", expected[2, 32:40].tolist(), flush=True)
            raise AssertionError(f"limit={limit} mismatches={mismatch.item()} local_max={(out-want).abs().max().item()}")
        times = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            run()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        per_rank = torch.tensor(statistics.median(times), device="cuda")
        dist.all_reduce(per_rank, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(f"PASS ranks={world} E={args.experts} H={args.hidden} I={args.intermediate} "
                  f"rows={args.rows} clamp={limit} idle_source={idle and world>1} mismatches=0 "
                  f"max_rank_median_ms={per_rank.item():.3f}", flush=True)
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
