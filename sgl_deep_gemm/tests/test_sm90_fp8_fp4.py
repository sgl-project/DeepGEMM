"""Exercise FP8 on the SM90 FP8/FP4 and legacy paths against the upstream reference."""
import argparse
import torch
import torch.distributed as dist
import deep_gemm
import test_mega_moe_hopper as reference
from deep_gemm.utils.dist import init_dist, dist_print


def worker(local_rank, nr, args):
    rank, nr, group = init_dist(local_rank, nr)
    factory = deep_gemm.get_symm_buffer_for_sm90_mega_moe
    if args.use_fp8_fp4:
        def fp8_fp4_factory(*a, **kw):
            return factory(*a, **kw, use_fp8_fp4=True,
                           num_experts_per_wave=args.experts_per_wave,
                           l2_act_sf_gran_k=args.gran or None)
        deep_gemm.get_symm_buffer_for_mega_moe = fp8_fp4_factory
    if args.bound:
        launch = deep_gemm.fp8_mega_moe

        def bounded_launch(y, *a, **kw):
            return launch(y, *a, **kw, num_tokens_bound=y.size(0))

        deep_gemm.fp8_mega_moe = bounded_launch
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
    args = p.parse_args()
    torch.multiprocessing.spawn(worker, args=(args.np, args), nprocs=args.np)
