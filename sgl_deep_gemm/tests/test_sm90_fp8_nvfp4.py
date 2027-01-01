"""SM90 NVFP4 routed weights with FP8 activations, including Graph input refresh.

The reference reads canonical checkpoint bytes, not the transformed kernel payload.
It reports total output error against effective-FP8 and original-NVFP4 references.
"""

import argparse
import math

import torch
import torch.distributed as dist


def make_weights(experts, n, k):
    codes = torch.randint(0, 16, (experts, n, k), device='cuda', dtype=torch.uint8)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    # Include zero groups and non-power-of-two E4M3 scales. No quantizer or
    # kernel decoder is used to construct the canonical checkpoint tensors.
    choices = torch.tensor([0.0, 0.0625, 0.0703125, 0.078125, 0.09375], device='cuda')
    scale = choices[torch.randint(choices.numel(), (experts, n, k // 16), device='cuda')]
    return packed.contiguous(), scale.to(torch.float8_e4m3fn)


def dequantize(weight, scale, global_scale, *, effective_fp8):
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=weight.device)
    values = values[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -values, values)
    values = values * scale.float().repeat_interleave(16, dim=-1)
    if effective_fp8:
        # Independent model of the SM90 decoder's E4M3 rounding and /8 range
        # normalization. The kernel restores 8 together with the global scale.
        values = (values / 8).to(torch.float8_e4m3fn).float() * 8
    row_scale = global_scale.repeat_interleave(values.size(0) // global_scale.numel())
    return values * row_scale[:, None]


def reference(x, xs, ids, route_weights, raw, globals_, rank, nr, group, args, effective_fp8):
    clamp = args.clamp
    from deep_gemm.utils.dist import uneven_all_gather

    m, hidden = x.shape
    sizes = torch.tensor([m], device='cuda', dtype=torch.long)
    if nr > 1:
        gathered_sizes = torch.empty(nr, device='cuda', dtype=torch.long)
        dist.all_gather_into_tensor(gathered_sizes, sizes, group=group)
        sizes = gathered_sizes
    sizes = sizes.tolist()
    total = sum(sizes)
    if total == 0:
        return torch.empty((0, hidden), device='cuda', dtype=torch.bfloat16)
    if nr > 1:
        x, xs, ids, route_weights = (uneven_all_gather(tensor, group=group) for tensor in (x, xs, ids, route_weights))
    x = (x.float().view(total, hidden // 128, 128) * xs.unsqueeze(-1)).view(total, hidden)
    combine = torch.zeros((total, ids.size(1), hidden), device='cuda', dtype=torch.float32)
    experts = raw[0][0].size(0)
    local_ids = ids[(ids >= rank * experts) & (ids < (rank + 1) * experts)]
    for expert in torch.unique(local_ids).tolist():
        token, slot = (ids == expert).nonzero(as_tuple=True)
        local = expert - rank * experts
        w1 = dequantize(raw[0][0][local], raw[0][1][local], globals_[0][local], effective_fp8=effective_fp8)
        gate, up = (x[token] @ w1.t()).chunk(2, dim=-1)
        if math.isfinite(clamp):
            gate = gate.clamp(max=clamp)
            up = up.clamp(min=-clamp, max=clamp)
        activation = gate * torch.sigmoid(args.activation_alpha * gate) * (up + args.activation_up_bias)
        activation *= route_weights[token, slot, None]
        chunks = activation.view(activation.size(0), -1, 128)
        scale = chunks.abs().amax(-1).clamp_min(1e-10) / 448.0
        activation = ((chunks / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).float() * scale.unsqueeze(-1)).view_as(
            activation
        )
        w2 = dequantize(
            raw[1][0][local], raw[1][1][local], globals_[1][local : local + 1], effective_fp8=effective_fp8
        )
        combine[token, slot] = (activation @ w2.t()).to(torch.bfloat16).float()
    if nr > 1:
        dist.all_reduce(combine, group=group)
    start = sum(sizes[:rank])
    return combine.sum(1).to(torch.bfloat16)[start : start + m].contiguous()


def errors(actual, expected):
    error = actual.float() - expected.float()
    max_abs = error.abs().max().item() if error.numel() else 0.0
    relative_l2 = (error.norm() / expected.float().norm().clamp_min(1e-20)).item()
    return max_abs, relative_l2


def run_case(args, rank, nr, group, tokens, fast_math, *, uneven=False):
    import deep_gemm
    from deep_gemm.utils import per_token_cast_to_fp8
    from deep_gemm.utils.dist import uneven_all_gather

    local_m = (tokens, tokens // 4, 1, 0)[rank] if uneven else tokens
    hidden, ih = args.hidden, args.ih
    epr, topk = args.experts_per_rank, args.topk
    num_experts = epr * nr
    torch.manual_seed(42 + 1009 * rank + tokens)
    raw = (make_weights(epr, 2 * ih, hidden), make_weights(epr, hidden, ih))
    # Gate and up have deliberately different, non-unit scales on every expert.
    l1_global = torch.stack(
        (torch.linspace(0.5, 0.9, epr, device='cuda'), torch.linspace(1.3, 1.8, epr, device='cuda')), dim=1
    )
    l2_global = torch.linspace(0.7, 1.4, epr, device='cuda')
    globals_ = (l1_global, l2_global)
    transformed = deep_gemm.transform_weights_for_fp8_nvfp4_mega_moe_sm90(
        *raw, l1_global, l2_global, kperm64=args.kperm64
    )
    hidden_states = torch.randn((local_m, hidden), device='cuda', dtype=torch.bfloat16) * 0.25
    if local_m > 1:
        hidden_states[0].zero_()
    x, xs = per_token_cast_to_fp8(hidden_states, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False)
    ids = torch.rand((local_m, num_experts), device='cuda').topk(topk, dim=-1).indices
    route_weights = torch.rand((local_m, topk), device='cuda')
    route_weights /= route_weights.sum(-1, keepdim=True)
    if local_m:
        ids[::3, -1] = -1
        route_weights[::3, -1] = 0.0
        if local_m > 1:
            ids[-1].fill_(-1)
            route_weights[-1].zero_()
    if args.swap_boundaries and not uneven:
        # Stripe a fixed histogram across the four sources. The second
        # replay rotates its destinations without changing any tile size.
        counts = torch.tensor([8, 9, 16, 17, 24, 25, 32, 33, 40, 41], device='cuda')
        experts = torch.arange(len(counts), device='cuda')
        routes = torch.repeat_interleave(experts, counts)[rank::nr]
        ids.fill_(-1)
        route_weights.zero_()
        ids[: routes.numel(), 0] = routes
        route_weights[: routes.numel(), 0] = 1.0
    route_shift = epr if nr > 1 else 1
    changed_ids = torch.where(ids >= 0, (ids + route_shift) % num_experts, ids)
    changed_states = -hidden_states * 0.75
    changed_x, changed_xs = per_token_cast_to_fp8(changed_states, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False)
    variants = ((x, xs, ids), (changed_x, changed_xs, changed_ids))
    inputs = (hidden_states, changed_states)
    capacity = max(128, tokens + 17)
    buf = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
        group, num_experts, capacity, topk, hidden, ih, use_fp8_fp4=True, l2_act_sf_gran_k=128
    )
    stats = torch.zeros(epr, device='cuda', dtype=torch.int32)
    y = torch.empty((local_m, hidden), device='cuda', dtype=torch.bfloat16)
    # Poison unused physical rows. A masked route must not read padding.
    buf.x.view(torch.uint8).fill_(0x7F)
    buf.x_sf.fill_(float('nan'))
    buf.topk_idx.fill_(-1)
    buf.topk_weights.zero_()

    def stage(index):
        # Exercise the wheel entry point. The reference keeps canonical K order.
        deep_gemm.mega_moe_pre_dispatch_sm90(
            inputs[index],
            variants[index][2].int(),
            route_weights,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            local_m,
            kperm64=args.kperm64,
        )

    def launch(recv_stats):
        deep_gemm.fp8_nvfp4_mega_moe(
            y,
            *transformed,
            buf,
            cumulative_local_expert_recv_stats=recv_stats,
            activation_clamp=args.clamp,
            fast_math=bool(fast_math),
            num_tokens_bound=tokens,
            activation_alpha=args.activation_alpha,
            activation_up_bias=args.activation_up_bias,
        )

    stage(0)
    launch(None)
    torch.cuda.synchronize()
    graph = None
    if args.graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(stats)
    stats.zero_()
    outputs = []
    # Stage routing and activations before each launch or replay. Only MegaMoE is captured.
    sequence = (0, 1, 0)
    for variant in sequence:
        stage(variant)
        y.fill_(float('nan'))
        if graph is None:
            launch(stats)
        else:
            graph.replay()
        outputs.append(y.clone())
    torch.cuda.synchronize()

    effective_refs, raw_refs = [], []
    for vx, vxs, vids in variants:
        effective_refs.append(reference(vx, vxs, vids, route_weights, raw, globals_, rank, nr, group, args, True))
        raw_refs.append(reference(vx, vxs, vids, route_weights, raw, globals_, rank, nr, group, args, False))
    ok = True
    measurements = torch.zeros(4, device='cuda', dtype=torch.float32)
    for output, index in zip(outputs, sequence):
        abs_error, relative_l2 = errors(output, effective_refs[index])
        raw_abs, raw_relative_l2 = errors(output, raw_refs[index])
        max_ref = effective_refs[index].float().abs().max().item() if local_m else 0.0
        ok &= bool(torch.isfinite(output).all())
        ok &= abs_error <= args.atol + args.rtol * max_ref and relative_l2 <= args.rtol
        ok &= raw_relative_l2 <= args.nvfp4_rtol
        if local_m > 1:
            # Row 0 has zero input; the last row has no valid route. Large
            # values on other rows must not relax these rows' absolute bound.
            ok &= output[[0, -1]].float().abs().max().item() <= 1e-6
        measurements = torch.maximum(
            measurements, torch.tensor([abs_error, relative_l2, raw_abs, raw_relative_l2], device='cuda')
        )
    # Restoring the input must restore the result within the same tolerances.
    restore_abs, restore_l2 = errors(outputs[2], outputs[0])
    max_original = outputs[0].float().abs().max().item() if local_m else 0.0
    ok &= restore_abs <= args.atol + args.rtol * max_original and restore_l2 <= args.rtol
    expected_stats = torch.zeros_like(stats)
    min_pool_rows = None
    for index in sequence:
        route = variants[index][2]
        route = uneven_all_gather(route, group=group) if nr > 1 else route
        counts = torch.bincount(route[route >= 0], minlength=num_experts)[rank * epr : (rank + 1) * epr].int()
        expected_stats += counts
        pool_rows = (((counts + 127) // 128) * 128).sum().item()
        min_pool_rows = pool_rows if min_pool_rows is None else min(min_pool_rows, pool_rows)
    ok &= torch.equal(stats, expected_stats)
    if args.require_ring:
        # Each expert's M tiles occupy consecutive 128-row slots. Processing
        # more rows than the allocated ring forces a slot to be recycled.
        ok &= 0 < buf.num_ring_tokens < min_pool_rows and buf.l2_lag_encoded > 0
    failed = torch.tensor([not ok], device='cuda', dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    dist.all_reduce(measurements, op=dist.ReduceOp.MAX, group=group)
    if rank == 0:
        print(
            f'NVFP4 M={tokens} uneven={uneven} fm={fast_math} graph={args.graph}: '
            f'effective_fp8(max_abs,rel_l2)={measurements[:2].tolist()} '
            f'raw_nvfp4(max_abs,rel_l2)={measurements[2:].tolist()} '
            f'ring_rows={buf.num_ring_tokens} min_pool_rows={min_pool_rows} '
            f'{"PASS" if not failed.item() else "FAIL"}',
            flush=True,
        )
    buf.destroy()
    dist.barrier(group=group)
    return not failed.item()


def worker(local_rank, args):
    from deep_gemm.utils.dist import init_dist

    rank, nr, group = init_dist(local_rank, args.np)
    try:
        passed = True
        for fast_math in args.fm:
            for m in args.m:
                passed &= run_case(args, rank, nr, group, m, fast_math)
            if args.uneven:
                passed &= run_case(args, rank, nr, group, 64, fast_math, uneven=True)
        if not passed:
            raise AssertionError('SM90 FP8/NVFP4 MegaMoE regression failed')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--np', type=int, default=1)
    parser.add_argument('--m', type=int, nargs='+', default=[0, 1, 64, 129])
    parser.add_argument('--fm', type=int, nargs='+', choices=(0, 1), default=[0, 1])
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--ih', type=int, default=512)
    parser.add_argument('--experts-per-rank', type=int, default=4)
    parser.add_argument('--topk', type=int, default=2)
    parser.add_argument('--activation-alpha', type=float, default=1.0)
    parser.add_argument('--activation-up-bias', type=float, default=0.0)
    parser.add_argument('--clamp', type=float, default=10.0)
    parser.add_argument('--graph', action='store_true')
    parser.add_argument('--kperm64', action='store_true')
    parser.add_argument(
        '--swap-boundaries',
        action='store_true',
        help='Exercise both sides of each NVFP4 swap-tail bucket with M=64 and EP4',
    )
    parser.add_argument('--uneven', action='store_true', help='Also test four ranks with M=64,16,1,0')
    parser.add_argument(
        '--require-ring', action='store_true', help='Require actual lag-ring slot recycling on every rank'
    )
    parser.add_argument('--atol', type=float, default=0.05)
    parser.add_argument('--rtol', type=float, default=0.05)
    parser.add_argument(
        '--nvfp4-rtol', type=float, default=0.12, help='Separate relative-L2 limit including NVFP4-to-FP8 rounding'
    )
    args = parser.parse_args()
    if args.swap_boundaries and (args.np != 4 or args.m != [64] or args.experts_per_rank != 4):
        parser.error('--swap-boundaries requires --np 4 --m 64 --experts-per-rank 4')
    if (
        args.np <= 0
        or min(args.m) < 0
        or args.experts_per_rank <= 0
        or not 0 < args.topk <= args.experts_per_rank * args.np
        or not 0 < args.hidden <= 8192
        or args.hidden % 512
        or not 512 <= args.ih <= 4096
        or args.ih % 256
    ):
        parser.error(
            'Require nonnegative M, valid top-k, H % 512 == 0 with H <= 8192, and I % 256 == 0 with 512 <= I <= 4096'
        )
    if args.uneven and args.np != 4:
        parser.error('--uneven requires --np 4')
    if args.require_ring and args.uneven:
        parser.error('--require-ring must be run separately from --uneven')
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        print('SKIP: requires SM90', flush=True)
    elif torch.cuda.device_count() < args.np:
        parser.error('Not enough visible CUDA devices for --np')
    else:
        torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.np)
