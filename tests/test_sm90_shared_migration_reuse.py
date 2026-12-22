"""Stress one SM90 symmetric allocation across native and migration launches.

Run with --ep 2 and --ep 8. For compute-sanitizer start each --rank separately
with MASTER_ADDR and MASTER_PORT set and the NVSHMEM symmetric memory backend.
"""

import argparse
import gc
import json
import os

import deep_gemm as dg
import torch
import torch.distributed as dist
from test_mega_moe_hopper_dynamic_migration import init_dist, layer, make_inputs


def launch(data, y, buf, weights, state, bound, split=False):
    x, ids, probs = data
    dg.mega_moe_pre_dispatch_sm90(
        x,
        ids,
        probs,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        len(x),
        routed_scaling_factor=1.5,
        migration=state,
        num_tokens_bound=bound,
    )
    mx = len(weights[0]) == 3
    op = dg.fp8_mxfp4_mega_moe if mx else dg.fp8_mega_moe
    op(
        y,
        *weights,
        buf,
        None,
        activation_clamp=10.0,
        num_tokens_bound=bound,
        migration=state,
        **({"split_k": split} if mx else {}),
    )


def inputs(buf, bound, pattern):
    rank = buf.group.rank()
    m = 0 if pattern == "single" and rank else bound
    data = make_inputs(
        buf, m, "uniform" if pattern == "uniform" else "hot", 5001 + bound
    )
    if pattern == "decode" and bound == 1:
        # Two experts per GPU, one row each. Both tiles can actually split.
        data[1][0] = torch.arange(2, device="cuda") + rank * (
            buf.num_experts // buf.group.size()
        )
    return data


def prepare(group, fmt, q, dry):
    # FP8 selects BM64 at 1024 and BM128 at 4096 on both EP sizes.
    h, i, local = {
        "tiled": (5120, 2304, 16),
        "row": (2048, 2048, 16),
        "fp8": (2048, 2048, 64),
    }[fmt]
    e = local * group.size()
    buf, state, weights = layer(group, (h, i, e, 2), fmt, q, 4096)
    assert buf.buffer.nbytes == buf.native_buffer_bytes + buf.migration_extra_bytes
    assert buf.migration_extra_bytes > 0 and len(buf.migration_views) == 8
    assert all(
        (v.data_ptr() - buf.buffer.data_ptr()) % 1024 == 0 for v in buf.migration_views
    )
    if dry and group.rank():
        return buf, state, weights, {}, {}
    native, active = {}, {}
    for bound in (1, 8, 64, 256, 512, 4096):
        data = inputs(buf, bound, "decode")
        for split in (True, False) if fmt == "tiled" and bound <= 512 else (False,):
            ref = torch.full_like(data[0], float("nan"))
            launch(data, ref, buf, weights, None, bound, split)
            if dry:
                continue
            torch.cuda.synchronize()
            assert torch.isfinite(ref).all()
            out = torch.empty_like(ref)
            graph = None
            if bound <= 512:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    launch(data, out, buf, weights, state, bound, split)
                stream.synchronize()
                dist.barrier(group=group)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    launch(data, out, buf, weights, state, bound, split)
            native[bound, split] = (data, ref, out, graph)
    for bound in (1024, 4096):
        for pattern in ("hot", "uniform", "single"):
            data = inputs(buf, bound, pattern)
            ref = torch.full_like(data[0], float("nan"))
            launch(data, ref, buf, weights, state, bound)
            if dry:
                continue
            torch.cuda.synchronize()
            assert torch.isfinite(ref).all()
            sends, bypass = state.planner.meta[:2].tolist()
            assert bypass == int(pattern == "uniform"), (
                fmt,
                q,
                bound,
                pattern,
                sends,
                bypass,
            )
            if not bypass and group.rank() == 0:
                assert sends > 0
            active[bound, pattern] = (data, ref, torch.empty_like(ref))
    return buf, state, weights, native, active


def exercise(group, fmt, q, dry):
    buf, state, weights, native, active = prepare(group, fmt, q, dry)
    dist.barrier(group=group)
    if dry:
        buf.destroy()
        return
    start = buf.native_buffer_bytes - (4 << 20) - 512
    flags = buf.buffer.narrow(0, start, 512)
    assert not flags.any()
    controls = [key for key in native if key[0] <= 512]
    patterns = list(active)
    # Add one Q0 prefill -> Q transition for every route, then 200 graph/eager pairs.
    rounds = 200 + len(patterns)
    snapshots = torch.empty((rounds, 2, 512), device="cuda", dtype=flags.dtype)
    bad = torch.empty((rounds, 2), device="cuda", dtype=torch.bool)
    meta = torch.empty((rounds, 2), device="cuda", dtype=torch.int32)
    epoch = state.planner.epoch.item()
    schedule = [((4096, False), key) for key in patterns]
    schedule.extend(
        (
            controls[t % len(controls)],
            patterns[(t % len(controls) + t // len(controls)) % len(patterns)],
        )
        for t in range(200)
    )
    assert len(set(schedule)) == len(native) * len(patterns)
    # Keep both transition directions free of host reads and collectives.
    for t, ((m, split), (bound, pattern)) in enumerate(schedule):
        data, ref, out, graph = native[m, split]
        x, expected, y = active[bound, pattern]
        out.fill_(float("nan"))
        y.fill_(float("nan"))
        if m == 4096:
            launch(data, out, buf, weights, None, m)
            snapshots[t, 0].copy_(flags)
        launch(x, y, buf, weights, state, bound)
        snapshots[t, 1].copy_(flags)
        if graph is not None:
            graph.replay()
            snapshots[t, 0].copy_(flags)
        meta[t].copy_(state.planner.meta[:2])
        # NaNs and sign-bit discrepancies both fail against the finite references.
        bad[t, 0].copy_((ref.view(torch.int16) != out.view(torch.int16)).any())
        bad[t, 1].copy_((expected.view(torch.int16) != y.view(torch.int16)).any())
    torch.cuda.synchronize()
    assert state.planner.epoch.item() == epoch + rounds
    assert not snapshots.any(), snapshots.nonzero()[:8].tolist()
    assert not bad.any(), [
        (t, side, schedule[t]) for t, side in bad.nonzero().tolist()[:8]
    ]
    plans = meta.tolist()
    for (_, (_, pattern)), (sent, bypass) in zip(schedule, plans):
        assert bypass == int(pattern == "uniform")
        if not group.rank() and not bypass:
            assert sent > 0
    print(
        "PASS",
        json.dumps(
            {
                "rank": group.rank(),
                "ep": group.size(),
                "fmt": fmt,
                "q": q,
                "rounds": rounds,
                "pairs": len(set(schedule)),
                "flags_checked": 2 * rounds,
                "calc_diff": 0,
                "bit_mismatches": 0,
                "bypass": sum(b for _, b in plans),
                "sends": sum(a for a, _ in plans),
                "graph_replays": sum(key[0] <= 512 for key, _ in schedule),
                "split_hints": sum(key[1] for key, _ in schedule),
                "native_bytes": buf.native_buffer_bytes,
                "shared_bytes": buf.buffer.nbytes,
            }
        ),
        flush=True,
    )
    dist.barrier(group=group)
    buf.destroy()


def worker(rank, ep, sanitize):
    if sanitize:
        import torch.distributed._symmetric_memory as symm

        torch.cuda.set_device(rank)
        dist.init_process_group("gloo", rank=rank, world_size=ep)
        torch.set_default_device("cuda")
        symm.set_backend("NVSHMEM")
        group = dist.group.WORLD
    else:
        _, _, group = init_dist(rank, ep)
    dry = os.environ.get("DG_JIT_DRY_RUN") == "1"
    for fmt in ("tiled", "row", "fp8"):
        for q in (2, 4):
            print("BEGIN", rank, ep, fmt, q, flush=True)
            exercise(group, fmt, q, dry)
            gc.collect()
            torch.cuda.empty_cache()
    dist.destroy_process_group()
    print("DONE", rank, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", type=int, required=True, choices=[2, 8])
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.rank is not None:
        worker(args.rank, args.ep, True)
    else:
        torch.multiprocessing.spawn(worker, args=(args.ep, False), nprocs=args.ep)
