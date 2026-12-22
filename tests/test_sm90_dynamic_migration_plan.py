"""EP2/4/8 histogram and cut planner against a CPU interval reference.

Run python tests/test_sm90_dynamic_migration_plan.py --rounds 100.
"""

import argparse
import itertools
import numpy as np
import torch
import torch.distributed as dist

import deep_gemm as dg
from deep_gemm.mega.dynamic_migration import _MigrationPlanner
from deep_gemm.utils.dist import init_dist


def reference(hist, rank, block_m, q):
    r, g = hist.shape
    n, slots = g // r, g // r + q
    rows = hist.sum(axis=0)
    remaining = ((rows + block_m - 1) // block_m).tolist()
    native = [sum(remaining[i * n : (i + 1) * n]) for i in range(r)]
    load, used = native.copy(), [0] * r
    ideal = (sum(load) + r - 1) // r
    skip = max(load) - ideal <= 1
    routes = [[] for _ in range(g)]
    moves = []
    if not skip:
        while True:
            available = [i for i in range(r) if used[i] < q and load[i] < ideal]
            if not available:
                break
            donor = max(range(r), key=load.__getitem__)
            dst = min(available, key=load.__getitem__)
            want = min(load[donor] - ideal, ideal - load[dst])
            if want <= 0:
                break
            choices = [
                e
                for e in range(donor * n, (donor + 1) * n)
                if remaining[e] and all(t // slots != dst for _, t in routes[e])
            ]
            if not choices:
                break
            e = max(choices, key=remaining.__getitem__)
            take = min(want, remaining[e])
            moves.append((e, dst, used[dst]))
            routes[e].append((take * block_m, dst * slots + n + used[dst]))
            used[dst] += 1
            remaining[e] -= take
            native[donor] -= take
            load[donor] -= take
            load[dst] += take

    assert not ({e // n for e, _, _ in moves} & {d for _, d, _ in moves})
    assert len(set((dst, slot) for _, dst, slot in moves)) == len(moves)
    fast = np.empty(g, dtype=np.int32)
    cuts = np.zeros((g, r, 3), dtype=np.int32)
    recv = np.zeros((r, r, slots), dtype=np.uint64)
    meta = np.zeros(2 + 3 * r * q, dtype=np.int32)
    tasks = sorted((t for t in moves if t[0] // n == rank), key=lambda m: native[m[1]])
    meta[:2] = len(tasks), skip
    for t, (e, dst, slot) in enumerate(tasks):
        meta[2 + 3 * t : 5 + 3 * t] = e % n, dst, slot
    sec = np.zeros((2, q), dtype=np.float32)
    for e, dst, slot in moves:
        if dst == rank:
            sec[:, slot] = (e * 2, e * 2 + 1)
    for e in range(g):
        home = (e // n) * slots + e % n
        cursor, parts = 0, []
        accounted = np.zeros(r, dtype=np.int64)
        for length, dest in routes[e] + [(rows[e], home)]:
            end = min(cursor + length, rows[e])
            prev = 0
            for src in range(r):
                start, stop = max(cursor, prev), min(end, prev + hist[src, e])
                if start < stop:
                    recv[dest // slots, src, dest % slots] = stop - start
                    accounted[src] += stop - start
                    if rank == src:
                        parts.append((stop - prev, start - prev, dest))
                prev += hist[src, e]
            cursor = end
        assert np.array_equal(accounted, hist[:, e])
        fast[e] = (
            e
            if skip
            else -(e * r + 1)
            if len(parts) > 1
            else parts[0][2]
            if parts
            else home
        )
        if routes[e] and parts:
            cuts[e, : len(parts)] = parts
    assert recv.sum() == hist.sum()
    return fast, cuts, recv[rank], meta, sec


def case(planner, block, trial):
    r, g, rank = planner.ranks, planner.experts, planner.rank
    rng = np.random.default_rng(1000 + trial)
    k = 1 if trial in (1, 2) else 4
    raw = []
    for src in range(r):
        if trial == 0:
            ids = np.empty((0, k), np.int32)
        elif trial == 1:
            ids = np.zeros((4097 if src == 0 else 0, 1), np.int32)
        elif trial == 2:
            ids = np.zeros((1024, 1), np.int32)
        elif trial == 3:
            ids = np.arange(8 * g, dtype=np.int32).reshape(-1, k) % g
        else:
            m = 0 if trial == 4 and src == 0 else int(rng.integers(513, 3100))
            ids = (rng.integers(0, g, (m, 1)) + np.arange(k)) % g
            ids[: m // 2] = np.arange(k)
            ids[::11, 1] = -1
            ids = ids.astype(np.int32)
        raw.append(ids)
    hist = np.stack([np.bincount(a[a >= 0], minlength=g) for a in raw])
    expected = reference(hist, rank, block, planner.q)
    if trial in (0, 3):
        assert expected[3][1] == 1
    if trial in (1, 2):
        assert expected[3][1] == 0
    ids = torch.as_tensor(raw[rank], device="cuda")
    m = ids.shape[0]
    x = torch.randn(m, 1024, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(m, k, device="cuda")
    padded = m if trial == 0 else (m + 127) // 128 * 128

    def allocate():
        return [
            torch.empty((padded, width), device="cuda", dtype=dtype)
            for width, dtype in (
                (1024, torch.float8_e4m3fn),
                (8, torch.float32),
                (k, torch.int64),
                (k, torch.float32),
            )
        ]

    native, out = allocate(), allocate()
    dg.mega_moe_pre_dispatch_sm90(x, ids, w, *native, m, 128, 1.5)
    return (x, ids, w, *out, m, 128, 1.5), native, hist, expected


def run_case(group, g, q, block, rounds):
    planner = _MigrationPlanner(group, g, q)
    fixtures = [case(planner, block, t) for t in range(6)]
    scales = torch.arange(2 * g, dtype=torch.float32, device="cuda").reshape(g, 2)
    rank, r = group.rank(), group.size()
    for step in range(1, rounds + 1):
        index = (step - 1) % len(fixtures)
        args, native, hist, expected = fixtures[index]
        planner.sent.fill_(9)
        planner.pre_dispatch(*args)
        planner.plan(block, scales if step % 3 else None)
        bank = step & 1
        assert planner.epoch.item() == step
        assert not planner.local.cpu().numpy().any()
        assert not planner.sent.cpu().numpy().any()
        assert (planner.ready[bank].cpu().numpy() == step).all()
        # The inactive bank may be reused by a faster peer's next planner.
        # Snapshot both banks before allowing that peer to publish another row.
        previous = planner.ready[1 - bank].cpu().numpy()
        dist.barrier(group=group)
        assert (previous == step - 1).all(), (rank, step, previous)
        np.testing.assert_array_equal(planner.hist[bank].cpu().numpy(), hist)
        actual = [planner.fast, planner.cuts, planner.recv[bank], planner.meta]
        if step % 3:
            actual.append(planner.secondary[bank])
        for name, x, ref in zip(
            ("fast", "cuts", "planned_recv", "send_meta", "secondary"), actual, expected
        ):
            np.testing.assert_array_equal(
                x.cpu().numpy(),
                ref,
                err_msg=f"{name} EP{r} G{g} BM{block} Q{q} rank{rank} step{step}",
            )
        if step <= len(fixtures):
            for index, (a, b) in enumerate(zip(args[3:7], native)):
                end = len(args[0]) if index < 2 else len(b)
                assert torch.equal(a[:end].view(torch.uint8), b[:end].view(torch.uint8))
    dist.barrier(group=group)
    if rank == 0:
        print(f"PASS EP={r} G={g} BM={block} Q={q} epochs={rounds}", flush=True)


def worker(local_rank, ep, args):
    # Start a fresh process per size. Symmetric-memory rendezvous sequence
    # numbers must not carry over from a subgroup with fewer participants.
    rank, world, group = init_dist(local_rank, ep)
    # EP2 G66 has alternating 8-byte row offsets and a two-element tail.
    sizes = (64, 66, 256, 288, 384) if ep == 2 else (64, 256, 288, 384)
    for g, q, bm in itertools.product(sizes, (2, 4), (64, 128)):
        run_case(group, g, q, bm, args.rounds)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    for ep in (2, 4, 8):
        torch.multiprocessing.spawn(worker, args=(ep, args), nprocs=ep)
