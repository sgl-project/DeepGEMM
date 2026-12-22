"""SM90 migration checks against the installed sgl-deep-gemm wheel.

Run python tests/test_mega_moe_hopper_dynamic_migration.py --ep 8
    --layouts fp8 tiled row --mode full
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist

import deep_gemm as dg
from deep_gemm.testing import calc_diff
from deep_gemm.utils.dist import init_dist, uneven_all_gather
from deep_gemm.mega.mxfp4 import _untile_mxfp4_weights_from_sm90
from deep_gemm.utils import per_token_cast_to_fp8

# Reuse the independent Hopper references from the sgl wheel test suite.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sgl_deep_gemm" / "tests"))
try:
    from test_sm90_fp8_mxfp4 import (
        quantize_mxfp4,
        logical_weights,
        reference as mx_reference,
    )
    from test_mega_moe_hopper import (
        _quantize_grouped_fp8_block_128_128,
        _dequant_block_128_128,
        _dequant_per_token_per_128_k,
        _swiglu_fp32,
    )
finally:
    sys.path.pop(0)


def layer(group, shape, layout, q, capacity, wave=None, min_tokens=512):
    h, i, e, k = shape
    rank, ep = group.rank(), group.size()
    torch.manual_seed(12345 + rank)
    quant = _quantize_grouped_fp8_block_128_128 if layout == "fp8" else quantize_mxfp4
    l1, l2 = [
        quant(
            torch.randn(e // ep, n, width, device="cuda", dtype=torch.bfloat16) * 0.05
        )
        for n, width in [(2 * i, h), (h, i)]
    ]
    if layout == "fp8":
        w = dg.transform_weights_for_mega_moe_sm90(l1, l2)
    else:
        w = dg.transform_weights_for_fp8_mxfp4_mega_moe_sm90(
            l1,
            l2,
            torch.rand(e // ep, device="cuda") + 0.5,
            torch.rand(e // ep, device="cuda") + 0.5,
            layout=layout,
        )
    buf = dg.get_symm_buffer_for_sm90_mega_moe(
        group,
        e,
        capacity,
        k,
        h,
        i,
        use_fp8_fp4=True,
        num_experts_per_wave=wave,
        num_borrowed_slots=q,
    )
    state = dg.SM90DynamicMigrationState(group, buf, *w, q, min_tokens)
    if layout != "fp8":
        state.gather_secondary_scales(w[0][2], w[1][2])
    return buf, state, w


def make_inputs(buf, m, pattern, seed):
    e, k, h = buf.num_experts, buf.num_topk, buf.hidden
    torch.manual_seed(seed + buf.group.rank())
    x = torch.randn(m, h, dtype=torch.bfloat16, device="cuda")
    scores = torch.randn(m, e, device="cuda")
    if pattern == "uniform":
        ids = torch.randperm(e, device="cuda")[
            torch.arange(m * k, device="cuda") % e
        ].view(m, k)
    else:
        scores[: m * 3 // 4, :k] += 20
        ids = scores.topk(k, dim=-1).indices
    return x, ids.int(), torch.softmax(torch.randn(m, k, device="cuda"), dim=1)


def forward(data, buf, w, y, state, bound, stats=None):
    x, ids, weights = data
    dg.mega_moe_pre_dispatch_sm90(
        x,
        ids,
        weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        x.size(0),
        routed_scaling_factor=1.5,
        migration=state,
        num_tokens_bound=bound,
    )
    op = dg.fp8_mxfp4_mega_moe if len(w[0]) == 3 else dg.fp8_mega_moe
    op(
        y,
        *w,
        buf,
        stats,
        activation_clamp=10.0,
        num_tokens_bound=bound,
        migration=state,
    )


def smoke(group, layout, q):
    shape = (1024, 1024, 64, 4)
    buf, state, w = layer(group, shape, layout, q, 1024)
    data = make_inputs(buf, 1024, "hot", 1)
    y = torch.empty_like(data[0])
    base = torch.empty_like(y)
    forward(data, buf, w, base, None, 1024)
    torch.cuda.synchronize()
    print("native ok", layout, flush=True)
    forward(data, buf, w, y, state, 1024)
    torch.cuda.synchronize()
    diff = calc_diff(y, base)
    print(
        "migration",
        layout,
        q,
        "diff",
        diff,
        "moves",
        state.planner.meta.tolist(),
        flush=True,
    )
    assert torch.isfinite(y).all() and diff == 0
    if group.rank() == 0:
        assert state.planner.meta[0].item() > 0
    dist.barrier()
    buf.destroy()


def metrics(y, ref, tol):
    assert torch.isfinite(y).all() and torch.isfinite(ref).all()
    if not y.numel():
        return dict(
            calc_diff=0.0,
            max_abs=0.0,
            relative_l2=0.0,
            mismatch_ratio=0.0,
            worst_index=-1,
        )
    delta = (y.float() - ref.float()).abs().flatten()
    diff = (
        calc_diff(y, ref)
        if torch.count_nonzero(ref)
        else (0.0 if torch.equal(y, ref) else 1.0)
    )
    info = dict(
        calc_diff=float(diff),
        max_abs=delta.max().item(),
        relative_l2=(delta.norm() / ref.float().norm().clamp_min(1e-12)).item(),
        mismatch_ratio=(delta != 0).float().mean().item(),
        worst_index=delta.argmax().item(),
    )
    assert diff < tol, (info, tol)
    return info


def fp8_reference(xf, sf, ids, weights, buf, w):
    """Hopper reference math, grouped by original owner to avoid replicating all weights."""
    group = buf.group
    n = buf.num_experts // group.size()
    rank = group.rank()
    # Reference cases have the same M on all ranks.
    m, k = ids.shape
    x = uneven_all_gather(_dequant_per_token_per_128_k(xf, sf), group=group)
    ids = uneven_all_gather(ids, group=group)
    weights = uneven_all_gather(weights, group=group)
    result = torch.zeros((len(x), k, buf.hidden), dtype=torch.float32, device=x.device)
    for j in range(n):
        rows, slots = torch.where(ids == rank * n + j)
        if not rows.numel():
            continue
        # Restore logical gate/up rows before applying the original block scales.
        raw = (
            w[0][0][j]
            .reshape(-1, 2, 8, buf.hidden)
            .transpose(0, 1)
            .reshape(-1, buf.hidden)
        )
        first = _dequant_block_128_128(raw, w[0][1][j])
        second = _dequant_block_128_128(w[1][0][j], w[1][1][j])
        act = _swiglu_fp32(x[rows] @ first.t(), 10.0) * weights[rows, slots, None]
        act = act.view(len(rows), -1, 128)
        scale = act.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0
        act = ((act / scale).to(torch.float8_e4m3fn).float() * scale).flatten(1)
        result[rows, slots] = (act @ second.t()).bfloat16().float()
    dist.all_reduce(result, group=group)
    return result[rank * m : (rank + 1) * m].bfloat16().sum(1)


def oracle(data, buf, w):
    x, ids, weights = data
    xf, sf = per_token_cast_to_fp8(
        x, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False
    )
    if len(w[0]) == 2:
        return fp8_reference(xf, sf, ids, weights * 1.5, buf, w)

    def logical(t, first):
        if t[0].ndim == 4:
            t = (_untile_mxfp4_weights_from_sm90(t[0]), *t[1:])
        return logical_weights(t, first)

    return mx_reference(
        xf,
        sf,
        ids.long(),
        weights * 1.5,
        logical(w[0], True),
        logical(w[1], False),
        buf.group.rank(),
        buf.group.size(),
        buf.group,
        buf.num_experts,
        buf.hidden,
        buf.intermediate_hidden,
        10.0,
        buf.l2_act_sf_gran_k,
    )


def input_digest(data, w):
    digest = hashlib.sha256()
    for t in (*data, *w[0], *w[1]):
        digest.update(t.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def verify(
    data,
    buf,
    w,
    state,
    bound,
    *,
    reference=False,
    graph=False,
    must_move=False,
    frozen=None,
):
    rank, ep = buf.group.rank(), buf.group.size()
    n = buf.num_experts // ep
    before = state.planner.epoch.item()
    m = len(data[0])
    y = torch.full_like(data[0], float("nan"))
    base = torch.full_like(y, float("nan"))
    stats = torch.zeros(n, device="cuda", dtype=torch.int32)
    if frozen is None:
        forward(data, buf, w, base, None, bound)
    else:
        assert frozen["sha256"] == input_digest(data, w)
        base.copy_(frozen["y"])
    forward(data, buf, w, y, state, bound, stats)
    info = dict(native=metrics(y, base, 1e-4))
    hist = torch.bincount(data[1].flatten().long(), minlength=buf.num_experts)
    dist.all_reduce(hist)
    assert torch.equal(stats.long(), hist[rank * n : (rank + 1) * n])
    active = state.active(bound, m)
    assert state.planner.epoch.item() == before + int(active)
    if not active:
        assert torch.equal(y, base)
    else:
        flags = state.planner.meta[:2].tolist()
        info.update(sends=flags[0], bypass=flags[1])
        if must_move and rank == 0:
            assert flags[0] > 0
        if flags[0]:
            assert torch.all(state.planner.sent[: flags[0]].long() > 0)
        bank = (before + 1) & 1
        occupied = state.planner.recv[bank, :, n:].long().sum(0) > 0
        assert (state.ready[bank].long()[occupied] == before + 1).all()
    if reference or frozen is not None:
        assert info["native"]["calc_diff"] == 0.0, info
    if reference:
        ref = oracle(data, buf, w)
        info.update(
            reference=metrics(y, ref, 0.07), baseline_reference=metrics(base, ref, 0.07)
        )
    if graph:
        first = y.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward(data, buf, w, y, state, bound)
        stream.synchronize()
        assert torch.equal(first, y)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            forward(data, buf, w, y, state, bound)
        start = state.planner.epoch.item()
        for t in range(200):
            y.fill_(float("nan"))
            g.replay()
            assert torch.equal(y, first), (rank, t, "graph result")
            assert torch.equal(y.view(torch.int16), first.view(torch.int16))
            assert state.planner.epoch.item() == start + (t + 1) * int(active)
        info["replays"] = 200
    return info


def suite(group, layout, args):
    rank = group.rank()
    configs = [(5120, 2304, 384, 6), (4096, 2048, 288, 8)]
    if layout == "fp8":
        configs.append((7168, 2048, 256, 8))
    if args.mode in ("sanitizer", "stress"):
        configs = [(5120, 2304, 64, 6)] if layout == "fp8" else [(1024, 1024, 64, 4)]
    for shape in configs:
        for q in (2, 4):
            wave = -1 if layout == "row" and q == 4 else None
            capacity = 3072 if args.mode == "full" else 1024
            print("BEGIN", args.mode, group.size(), layout, shape, q, wave, flush=True)
            # Check actual BM64 migration below the default bypass threshold.
            # Mixed stress and all benchmarks retain the default threshold.
            threshold = 0 if layout == "fp8" and args.mode != "stress" else 512
            buf, state, w = layer(group, shape, layout, q, capacity, wave, threshold)
            if layout == "fp8" and shape[0] == 5120:
                assert [t[1][0].nbytes for t in w] == [5760, 2880]
            if args.mode == "stress":
                worst = 0.0
                for t in range(200):
                    bound = (1024, 256, 769, None, 512, 1024, 641, 1024)[t % 8]
                    m = bound or 1024
                    if t % 8 == 2:
                        m = 0 if rank == t // 8 % group.size() else m - 3 * rank
                    if t % 8 == 3:
                        m = 0 if rank != 0 else 777
                    if t % 8 == 6:
                        m = 0
                    pattern = "uniform" if t % 8 in (4, 5) else "hot"
                    data = make_inputs(buf, m, pattern, 100 + t * 37)
                    info = verify(data, buf, w, state, bound)
                    if t % 8 in (5, 6):
                        assert info["bypass"]
                    worst = max(worst, info["native"]["calc_diff"])
                    if t % 20 == 0:
                        print("stress", t, flush=True)
                print("PASS stress", layout, q, 200, worst, flush=True)
            else:
                sizes = (1024, 2048, 3072) if args.mode == "full" else (1024,)
                if layout == "fp8":
                    small = (
                        128
                        if args.mode == "full"
                        else (256 if group.size() == 2 else 64)
                    )
                    sizes = (small, *sizes)
                for m in sizes:
                    bm = dg._C.get_block_m_for_sm90_fp8_fp4_mega_moe(
                        group.size(),
                        shape[2],
                        q,
                        m,
                        shape[3],
                        shape[0],
                        shape[1],
                        buf.l2_act_sf_gran_k,
                        layout != "fp8",
                        layout == "tiled",
                    )
                    if layout == "fp8":
                        assert bm == (64 if m == small else 128)
                    data = make_inputs(buf, m, "hot", 821 + m)
                    # The instrumented process runs the entire Q>0 path. Use a
                    # separately saved native result from the identical inputs.
                    frozen = None
                    if args.mode == "sanitizer" and getattr(args, "q0_dir", None):
                        path = Path(args.q0_dir) / f"{layout}-m{m}-q{q}-r{rank}.pt"
                        if args.save_q0:
                            base = torch.full_like(data[0], float("nan"))
                            forward(data, buf, w, base, None, m)
                            assert torch.isfinite(base).all()
                            torch.save(
                                dict(sha256=input_digest(data, w), y=base.cpu()), path
                            )
                            print("FROZEN", path, flush=True)
                            continue
                        frozen = torch.load(path, map_location="cpu", weights_only=True)
                    info = verify(
                        data,
                        buf,
                        w,
                        state,
                        m,
                        reference=args.mode == "full",
                        graph=args.mode == "full",
                        must_move=True,
                        frozen=frozen,
                    )
                    print(
                        "PASS",
                        json.dumps(
                            dict(
                                shape=shape,
                                q=q,
                                layout=layout,
                                m=m,
                                bm=bm,
                                rank=rank,
                                **info,
                            )
                        ),
                        flush=True,
                    )
            torch.cuda.synchronize()
            dist.barrier()
            buf.destroy()
            del w, state, buf


def parity(group, layout):
    """Use SGLang's unchanged native buffer choice, including legacy FP8."""
    shape = (5120, 2304, 384, 6)
    h, i, e, k = shape
    cap = 8192
    rank = group.rank()
    if layout == "fp8":
        native = dg.get_symm_buffer_for_mega_moe(
            group, e, cap, k, h, i, mma_type="fp8xfp8"
        )
    else:
        native = dg.get_symm_buffer_for_sm90_mega_moe(
            group, e, cap, k, h, i, use_fp8_fp4=True
        )
    q2_results = {}
    for q in (2, 4):
        buf, state, weights = layer(group, shape, layout, q, cap)

        def tile(rows, q=q, gran=buf.l2_act_sf_gran_k):
            return dg._C.get_block_m_for_sm90_fp8_fp4_mega_moe(
                group.size(),
                e,
                q,
                max(rows, 1),
                k,
                h,
                i,
                gran,
                layout != "fp8",
                layout == "tiled",
            )

        for step, counts in enumerate(
            (
                [64] * 8,
                [512] * 8,
                [1024] * 8,
                [0, 256, 2048, 0, 1024, 0, 4096, 0],
                [0, 0, 0, 4096, 0, 0, 0, 0],
                [777] + [0] * 7,
                [257, 256] * 4,
                [0] * 8,
                [4096] * 8,
            )
        ):
            m = counts[rank]
            x, ids, wt = make_inputs(buf, m, "hot", 7100 + step)

            def run(b, s, bound):
                y = torch.full(
                    (max(m, 1), h), float("nan"), device="cuda", dtype=torch.bfloat16
                )
                forward((x, ids, wt), b, weights, y, s, bound)
                return y[:m]

            ref = run(native, None, None)
            assert torch.isfinite(ref).all()
            unified = run(buf, None, None) if layout == "fp8" else ref
            for bound in (max(1, max(counts)), None):
                epoch = state.planner.epoch.item()
                y = run(buf, state, bound)
                active = state.active(bound, max(m, 1))
                assert state.planner.epoch.item() == epoch + int(active)
                # Legacy FP8 promotes partial sums differently from split-M.
                # Check both the actual framework baseline and unified Q0.
                same_tile = not active or all(
                    tile(c) == tile(bound or cap) for c in counts
                )
                metrics(y, ref, 1e-3)
                if same_tile:
                    assert torch.equal(y.view(torch.int16), unified.view(torch.int16))
                if same_tile and layout == "fp8" and tile(bound or cap) == 64:
                    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
                if q == 2:
                    q2_results[step, bound] = y.clone()
                else:
                    assert torch.equal(
                        y.view(torch.int16), q2_results[step, bound].view(torch.int16)
                    )
                if max(counts) == 4096 and 0 in counts:
                    bank = (epoch + 1) & 1
                    recv = state.planner.recv[bank, :, e // group.size() :].long()
                    occupied = recv.sum(0) > 0
                    assert (state.ready[bank].long()[occupied] == epoch + 1).all()
                    moved = (recv.sum() if not m else recv.new_zeros(())).clone()
                    dist.all_reduce(moved)
                    assert moved.item() > 0, (q, counts, bound)
        dist.barrier()
        buf.destroy()
        if rank == 0:
            print("PASS parity", layout, q, flush=True)
    native.destroy()


def worker(rank, args):
    _, _, group = init_dist(rank, args.ep)
    for layout in args.layouts:
        if args.mode == "parity":
            assert args.ep == 8
            parity(group, layout)
        elif args.mode == "smoke":
            smoke(group, layout, 2)
        else:
            suite(group, layout, args)
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ep", type=int, default=2)
    p.add_argument(
        "--layouts",
        nargs="+",
        choices=["fp8", "tiled", "row"],
        default=["fp8", "tiled", "row"],
    )
    p.add_argument(
        "--mode",
        choices=["smoke", "full", "stress", "sanitizer", "parity"],
        default="smoke",
    )
    args = p.parse_args()
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.ep)
