"""Exercise FP8 on the SM90 FP8/FP4 and legacy paths against the upstream reference."""
import argparse
import os
import torch
import torch.distributed as dist
import deep_gemm
import test_mega_moe_hopper as reference
from deep_gemm.utils.dist import init_dist, dist_print


def worker(local_rank, num_local_ranks, args):
    rank, nr, group = init_dist(local_rank, num_local_ranks)
    original_sms = deep_gemm.get_num_sms()
    if args.shape_boundaries:
        # On 78 SMs this capacity needs a 1060-byte sliced-combine work
        # list, exceeding the four 256-byte SFA stages. FP8 must fall back.
        os.environ['DG_PRINT_CONFIGS'] = '1'
        deep_gemm.set_num_sms(78)
        args.m, args.hidden, args.ih = [4], 4096, 2048
        args.capacity, args.experts_per_rank, args.gran = 20480, 8, 128
    factory = deep_gemm.get_symm_buffer_for_sm90_mega_moe
    if args.use_fp8_fp4:
        def fp8_fp4_factory(*a, **kw):
            return factory(*a, **kw, use_fp8_fp4=True,
                           num_experts_per_wave=args.experts_per_wave,
                           l2_act_sf_gran_k=args.gran or None)
        deep_gemm.get_symm_buffer_for_mega_moe = fp8_fp4_factory
    if args.bound:
        unbounded_launch = deep_gemm.fp8_mega_moe

        def bounded_launch(y, *a, **kw):
            return unbounded_launch(y, *a, **kw, num_tokens_bound=y.size(0))

        deep_gemm.fp8_mega_moe = bounded_launch
    if args.use_fp8_fp4:
        launch = deep_gemm.fp8_mega_moe
        checked_contracts = False

        def check_contracts(y, l1_weights, l2_weights, *a, **kw):
            nonlocal checked_contracts
            if not checked_contracts:
                checked_contracts = True
                weights = (l1_weights, l2_weights)
                checked_scales = 0
                for layer, (weight, sf) in enumerate(weights):
                    bad_scales = [sf.cpu()]
                    if num_local_ranks > 1:
                        bad_scales.append(sf.to(torch.device('cuda', (local_rank + 1) % num_local_ranks)))
                    for bad_sf in bad_scales:
                        bad_weights = list(weights)
                        bad_weights[layer] = (weight, bad_sf)
                        expression = f'l{layer + 1}_weights_sf.'
                        expression += 'is_cuda()' if bad_sf.device.type == 'cpu' else 'device() == y.device()'
                        try:
                            launch(y, *bad_weights, *a, **dict(kw, cumulative_local_expert_recv_stats=None))
                        except RuntimeError as error:
                            assert expression in str(error), str(error)
                        else:
                            raise AssertionError(f'Invalid scale device was not rejected: {expression}')
                        checked_scales += 1
                dist_print(f'FP8 invalid scale device checks={checked_scales} OK', once_in_node=True)
                if args.shape_boundaries:
                    m, hidden = y.shape
                    bad_outputs = (
                        (torch.empty((m, hidden), dtype=torch.bfloat16, device='cpu'), 'y.is_cuda()'),
                        (torch.empty((m, hidden), dtype=torch.float32, device=y.device), 'y.scalar_type()'),
                        (torch.empty((m, hidden, 1), dtype=y.dtype, device=y.device), 'y.dim()'),
                        (torch.empty((m, hidden * 2), dtype=y.dtype, device=y.device)[:, ::2], 'y.is_contiguous()'),
                        (torch.empty((m, hidden + 128), dtype=y.dtype, device=y.device), 'y.size(1) == hidden'),
                    )
                    for bad_y, expression in bad_outputs:
                        try:
                            launch(bad_y, l1_weights, l2_weights, *a, **dict(kw, cumulative_local_expert_recv_stats=None))
                        except RuntimeError as error:
                            assert expression in str(error), str(error)
                        else:
                            raise AssertionError(f'Invalid output was not rejected: {expression}')
                    dist_print('FP8 invalid output checks=5 OK', once_in_node=True)
            return launch(y, l1_weights, l2_weights, *a, **kw)

        deep_gemm.fp8_mega_moe = check_contracts
    for m in args.m:
        for fm in (True, False):
            cfg = dict(num_max_tokens_per_rank=max(m, args.capacity, 128), num_tokens=m,
                       hidden=args.hidden, intermediate_hidden=args.ih,
                       num_experts=args.experts_per_rank * nr, num_topk=6,
                       fast_math=fm, num_repeated_launches=1,
                       num_graph_replays=2)
            # Keep scenario IDs stable: the reference derives RNG seeds from them.
            reference._run_accuracy_scenario(f'fp8.fused{args.use_fp8_fp4}.m{m}.fm{int(fm)}', cfg,
                                    rank, nr, group, 0.01)
    dist_print('FP8 SUMMARY fails=[]', once_in_node=True)
    deep_gemm.set_num_sms(original_sms)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--np', type=int, default=1)
    p.add_argument('--m', type=int, nargs='+', default=[1, 64, 256, 1024])
    p.add_argument('--hidden', type=int, default=4096)
    p.add_argument('--ih', type=int, default=2048)
    p.add_argument('--experts-per-rank', type=int, default=32)
    p.add_argument('--use-fp8-fp4', action='store_true', help='Use the SM90 FP8/FP4 path instead of legacy FP8')
    p.add_argument('--capacity', type=int, default=128)
    p.add_argument('--bound', action='store_true')
    p.add_argument('--experts-per-wave', type=int, default=None)
    p.add_argument('--gran', type=int, choices=(64, 128), default=0)
    p.add_argument('--shape-boundaries', action='store_true',
                   help='Check output rejection and the large-capacity FP8 combine fallback')
    args = p.parse_args()
    if args.shape_boundaries and (args.np != 1 or int(os.environ.get('WORLD_SIZE', 1)) != 1 or not args.use_fp8_fp4):
        p.error('--shape-boundaries requires one global rank and --use-fp8-fp4')
    torch.multiprocessing.spawn(worker, args=(args.np, args), nprocs=args.np)
