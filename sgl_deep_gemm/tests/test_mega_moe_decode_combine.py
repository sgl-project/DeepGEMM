"""Check default FP32 and opt-in atomic combine across decode and prefill.

Run with torchrun --standalone --nproc-per-node=8 sgl_deep_gemm/tests/test_mega_moe_decode_combine.py
"""

import os

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8


def make_weights(groups, n, k):
    w = torch.randn((groups * n, k), device='cuda', dtype=torch.bfloat16) * 0.02
    packed, sf = per_token_cast_to_fp4(w, use_ue8m0=True, gran_k=32)
    scales = deep_gemm.transform_sf_into_required_layout(sf.view(groups, n, -1), n, k, (1, 32), groups)
    return packed.view(groups, n, -1), scales


def check_decode_combine(hidden):
    rank, ranks = dist.get_rank(), dist.get_world_size()
    assert ranks >= 2
    torch.manual_seed(1234 + rank)
    wide = ranks == 32 and hidden == 7168
    intermediate, local_experts = (3072, 18) if wide else (1024, 16)
    topk = 8
    experts, capacity = ranks * local_experts, 768 if wide else (256 if ranks > 16 else 128)
    w1, w2 = deep_gemm.transform_weights_for_mega_moe(
        make_weights(local_experts, intermediate * 2, hidden),
        make_weights(local_experts, hidden, intermediate), 'swiglu', 'fp8xfp4')
    buf = deep_gemm.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, experts, capacity, topk, hidden, intermediate, mma_type='fp8xfp4')

    def launch(out, counts):
        counts.zero_()
        deep_gemm.fp8_fp4_mega_moe(out, w1, w2, buf, recipe=(1, 1, 32),
                                   cumulative_local_expert_recv_stats=counts)

    # Pad with masked rows to force the general combine on every rank without changing any valid route.
    ref = torch.empty((capacity, hidden), dtype=torch.bfloat16, device='cuda')
    ref_counts = torch.empty(local_experts, dtype=torch.int32, device='cuda')
    counts = torch.empty_like(ref_counts)
    # Straddle both SM107 tile transitions and mix tiles across ranks.
    small, medium = (rows * local_experts // topk for rows in (4, 16))
    # Both L1 tails must also work with a general-path peer and a small sender.
    extended = (95, 96, 97, 128, 129 if rank % 2 else 128, 1 if rank % 2 else 97) if ranks > 16 else ()
    # The padded 768-row reference uses the original K=128 stages.
    dense = (256, 512, 512 if rank % 2 else 1) if wide else ()
    for batch in (1, small, small + 1, 16, 17, medium, medium + 1, 64, medium + 1 if rank % 2 else small,
                  65 if rank % 2 else 4, 0 if rank % 2 else 64, 1 if rank % 2 else 64,
                  65 if rank % 2 else 1, *extended, *dense):
        out = torch.empty_like(ref[:batch])
        buf.topk_idx.fill_(-1)
        launch(out, counts)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(out, counts)
        for step in range(12 if wide else 10):
            x = torch.randn_like(ref)
            if step == 0:
                x.zero_()
            q, sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            buf.x[:capacity].copy_(q)
            buf.x_sf[:capacity].copy_(sf)
            ids = torch.rand(batch, experts, device='cuda').topk(topk, dim=-1).indices
            if step >= 10:
                # At batch 64, experts 0 and 2 each fill one tile on rank 0.
                # Add a 65th row to expert 2, leave expert 1 empty and give
                # the returning pull groups several more tiles to process.
                ids.fill_(-1)
                if batch in (97, 128):
                    # Count two direct rows per peer before the overflow.
                    # Exercise the last row in the first tile and the first
                    # row in the next tile with every source contributing.
                    ids[:3, 0] = 0
                    if rank == 0 and step == 11:
                        ids[3, 0] = 0
                else:
                    if rank == 0:
                        ids[:64, 0] = 0
                        ids[:64, 1] = 2
                    elif rank == 1 and step == 11:
                        ids[:1, 1] = 2
                if rank < 4:
                    ids[:64, 2:] = torch.arange(3, topk + 1, device='cuda')
            elif step == 9:
                # Exercise a completely empty task queue after a busy replay.
                ids.fill_(-1)
            elif step == 8:
                # Force repeated pulls for the last expert after a partially filled
                # first block, with different source counts on every rank.
                ids.fill_(-1)
                ids[:, -1] = local_experts - 1
                ids[:rank, 0] = 0
            elif step == 6:
                # Exercise the largest one-based source index with just one live route per sender.
                ids.fill_(-1)
                if batch:
                    ids[-1, -1] = experts - 1
            elif step == 2 and ranks > 16 and batch >= 4:
                # Two and three routes fit in a count. Four need the source array.
                # Include both ends of the 10-bit index range at batch 128.
                ids.fill_(-1)
                ids[:2, 1] = 1
                ids[0, 0] = 2
                ids[-2:, -1] = 2
                ids[:4, 2] = 3
            elif step == 4 and ranks == 32:
                # Put the only nonempty source in the high bit of the warp ballot.
                if rank != 31:
                    ids.fill_(-1)
            elif step % 2:
                # Move all the work to one peer and leave entire rows or individual slots inactive.
                ids.copy_(torch.arange(topk, device='cuda') + (step // 2 % ranks) * local_experts)
                ids[::3] = -1
                ids[:, 1::3] = -1
            buf.topk_idx[:batch].copy_(ids)
            buf.topk_weights[:capacity].uniform_(-1, 1)
            launch(ref, ref_counts)
            # Exercise both parities and check the result after each replay.
            for _ in range(3):
                out.fill_(float('nan'))
                graph.replay()
                assert torch.equal(out.view(torch.int16), ref[:batch].view(torch.int16)), (rank, batch, step)
                assert torch.equal(counts, ref_counts), (rank, batch, step)
        del graph
        if rank == 0:
            print(f'Passed decode combine with hidden {hidden}, rank 0 batch {batch}', flush=True)
    dist.barrier()
    buf.destroy()


def check_atomic_combine():
    rank, ranks = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(4321 + rank)
    hidden, intermediate, local_experts, topk = 2048, 1024, 16, 8
    capacity = 129
    w1, w2 = deep_gemm.transform_weights_for_mega_moe(
        make_weights(local_experts, intermediate * 2, hidden),
        make_weights(local_experts, hidden, intermediate), 'swiglu', 'fp8xfp4')
    buf = deep_gemm.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, ranks * local_experts, capacity, topk, hidden, intermediate, mma_type='fp8xfp4')
    ref = torch.empty((capacity, hidden), dtype=torch.bfloat16, device='cuda')
    x, sf = per_token_cast_to_fp8(torch.randn_like(ref), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    buf.x[:capacity].copy_(x)
    buf.x_sf[:capacity].copy_(sf)
    buf.topk_weights[:capacity].fill_(1)
    peer = (rank + 1) % ranks

    def launch(out):
        deep_gemm.fp8_fp4_mega_moe(out, w1, w2, buf, recipe=(1, 1, 32))

    # A single live route gives the same BF16 result for atomic and FP32 combine.
    # Put it outside slots 0 and 1 so writing to a parity slot cannot pass by accident.
    buf.topk_idx.fill_(-1)
    buf.topk_idx[:capacity, -1] = peer * local_experts
    launch(ref)
    assert torch.count_nonzero(ref).item() > 0
    for batch in (128, 1 if rank % 2 else 129, 129 if rank % 2 else 128, 65 if rank % 2 else 129):
        out = torch.empty_like(ref[:batch])
        launch(out)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(out)
        for _ in range(3):
            out.fill_(float('nan'))
            graph.replay()
            assert torch.equal(out, ref[:batch]), (rank, batch)
        del graph

    # Two BF16 contributions round once in either mode. Every producer
    # now serves both destinations, one atomic and one ordinary on EP8.
    buf.topk_idx[:capacity, -2] = rank * local_experts + 1
    launch(ref)
    batch = 129 if rank % 2 else 64
    out = torch.empty_like(ref[:batch])
    for _ in range(3):
        launch(out)
        assert torch.equal(out, ref[:batch]), (rank, batch)

    # Dirty both ordinary route slots before an empty decode. Repeat on both parities.
    out = torch.empty_like(ref[:128])
    for _ in range(2):
        buf.topk_idx.fill_(-1)
        buf.topk_idx[:capacity, 0] = peer * local_experts
        buf.topk_idx[:capacity, 1] = peer * local_experts + 1
        launch(ref)
        buf.topk_idx.fill_(-1)
        launch(out)
        assert torch.count_nonzero(out).item() == 0, rank
        launch(out)
        assert torch.count_nonzero(out).item() == 0, rank
    dist.barrier()
    buf.destroy()
    if rank == 0:
        print('Passed atomic combine with mixed batches and reused workspace', flush=True)


if __name__ == '__main__':
    os.environ['DG_MEGA_MOE_IN_KERNEL_COMBINE'] = '0'
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', device_id=torch.device('cuda', torch.cuda.current_device()))
    for hidden in (2048, 7168):
        check_decode_combine(hidden)
    if torch.cuda.get_device_capability()[0] == 10:
        os.environ['DG_MEGA_MOE_IN_KERNEL_COMBINE'] = '1'
        check_atomic_combine()
    dist.destroy_process_group()
