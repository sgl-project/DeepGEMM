"""Correctness tests for 2-level hierarchical cross-node MegaMoE.

Runs native CUDA helper unit tests on a single GPU, and runs full distributed
hierarchical MegaMoE tests (single-pass, 2-pass Ov2 / 2-chunk pipeline, 1-chunk
overlap, heterogeneous per-rank token counts with idle ranks, FP8/BF16 backward,
and overlapped shared-expert accumulation) under ``torchrun`` with any even
``world_size >= 4`` (either single-host simulated 2-node split or true 2-node
EP over NVLink + RDMA; set ``DG_TEST_HIER_GIN=1`` to also test NCCL GIN).
"""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F

from deep_gemm.mega.hierarchical import (
    _hier_bf16_add,
    _hier_dequant_fp8_g32_add_,
    _hier_fp8_row_bytes,
    _hier_fwd_row_bytes,
    _hier_pack_fwd,
    _hier_quant_bf16_to_fp8_g32,
    _hier_split_ids,
    _hier_unpack_fwd,
)


def test_cuda_helpers() -> None:
    if not torch.cuda.is_available():
        return
    device = torch.device('cuda')
    torch.manual_seed(42)

    # 1. _hier_split_ids
    ids = torch.randint(0, 64, (512, 8), dtype=torch.int32, device=device)
    loc_out = torch.empty_like(ids)
    rem_out = torch.empty(ids.shape, dtype=torch.int16, device=device)
    _hier_split_ids(ids, loc_out, rem_out, 0, 32, 32, 64)
    exp_loc = torch.where((ids >= 0) & (ids < 32), ids, -1)
    exp_rem = torch.where((ids >= 32) & (ids < 64), ids - 32, -1).to(torch.int16)
    assert torch.equal(loc_out, exp_loc), 'local split mismatch'
    assert torch.equal(rem_out, exp_rem), 'remote split mismatch'

    # 2. _hier_pack_fwd + _hier_unpack_fwd (int64, int32, and count=0 sentinel)
    T, H, TOPK, SF_B = 128, 2048, 8, 64
    rb = _hier_fwd_row_bytes(H, SF_B, TOPK)
    x_fp8 = torch.randn((T, H), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    x_sf = torch.randint(0, 2**30, (T, SF_B // 4), dtype=torch.int32, device=device)
    rem_i16 = rem_out[:T].contiguous()
    w = torch.rand((T, TOPK), dtype=torch.float32, device=device)
    pkt = torch.empty(T * rb, dtype=torch.uint8, device=device)
    nb_fwd = _hier_pack_fwd(
        pkt,
        x_fp8,
        x_sf,
        rem_i16,
        w,
        src_row_start=0,
        dst_row_start=0,
        count=T,
        hidden=H,
        sf_row_bytes=SF_B,
        num_topk=TOPK,
        fwd_row_bytes=rb,
    )
    assert nb_fwd == T * rb
    for id_dtype in (torch.int64, torch.int32):
        ox = torch.empty_like(x_fp8)
        osf = torch.empty_like(x_sf)
        oids = torch.empty((T, TOPK), dtype=id_dtype, device=device)
        ow = torch.empty_like(w)
        _hier_unpack_fwd(
            pkt,
            ox,
            osf,
            oids,
            ow,
            src_row_start=0,
            dst_row_start=0,
            count=T,
            hidden=H,
            sf_row_bytes=SF_B,
            num_topk=TOPK,
            fwd_row_bytes=rb,
        )
        assert torch.equal(x_fp8.view(torch.uint8), ox.view(torch.uint8))
        assert torch.equal(x_sf, osf)
        assert torch.equal(rem_i16.to(id_dtype), oids)
        assert torch.equal(w, ow)
        # count=0 sentinel write
        oids[:1].fill_(7)
        ow[:1].fill_(1.0)
        _hier_unpack_fwd(
            pkt,
            ox,
            osf,
            oids,
            ow,
            src_row_start=0,
            dst_row_start=0,
            count=0,
            hidden=H,
            sf_row_bytes=SF_B,
            num_topk=TOPK,
            fwd_row_bytes=rb,
        )
        assert (oids[0] == -1).all() and (ow[0] == 0.0).all()

    # 3. _hier_bf16_add
    T = 256
    src = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    rem = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    sh = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    dst_add = torch.empty_like(src)
    _hier_bf16_add(dst_add, src, rem, sh)
    ref = (src.float() + rem.float() + sh.float()).to(torch.bfloat16)
    assert torch.equal(dst_add, ref), 'bf16_add exact mismatch'

    # 4. _hier_quant_bf16_to_fp8_g32 + _hier_dequant_fp8_g32_add_
    fp8_rb = _hier_fp8_row_bytes(H)
    buf = torch.empty(T * fp8_rb, dtype=torch.uint8, device=device)
    nb = _hier_quant_bf16_to_fp8_g32(rem, buf, fp8_row_bytes=fp8_rb)
    assert nb == buf.numel()

    dst = torch.empty_like(src)
    _hier_dequant_fp8_g32_add_(dst, buf, src_bf16=src, shared_bf16=sh, fp8_row_bytes=fp8_rb)
    cos = F.cosine_similarity(dst.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.999, f'dequant+add+shared cosine too low: {cos}'


def test_distributed_hierarchical() -> None:
    if 'RANK' not in os.environ or 'WORLD_SIZE' not in os.environ:
        return
    import deep_gemm as dg

    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', timeout=timedelta(seconds=300))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size >= 4 and world_size % 2 == 0, (
        f'Distributed hierarchical test requires even world_size >= 4; got {world_size}'
    )

    # Requires SM10x hardware for fp8_fp4_mega_moe
    if torch.cuda.get_device_capability()[0] != 10:
        dist.destroy_process_group()
        return

    node_size = world_size // 2
    use_gin = int(os.environ.get('DG_TEST_HIER_GIN', '0') or 0) != 0
    H, INTER = 2048, 1024
    E_PER_RANK = 4
    E_TOTAL = E_PER_RANK * world_size
    TOPK = 4
    MAX_T = 256

    torch.manual_seed(123 + rank)
    w13_raw = torch.randint(-8, 8, (E_PER_RANK, 2 * INTER, H // 2), dtype=torch.int8, device='cuda')
    w2_raw = torch.randint(-8, 8, (E_PER_RANK, H, INTER // 2), dtype=torch.int8, device='cuda')
    s13_fp32 = torch.full((E_PER_RANK, 2 * INTER, H // 32), 0.125, dtype=torch.float32, device='cuda')
    s2_fp32 = torch.full((E_PER_RANK, H, INTER // 32), 0.125, dtype=torch.float32, device='cuda')
    s13_req = dg.transform_sf_into_required_layout(
        s13_fp32, mn=2 * INTER, k=H, recipe=(1, 32), num_groups=E_PER_RANK, disable_ue8m0_cast=False
    )
    s2_req = dg.transform_sf_into_required_layout(
        s2_fp32, mn=H, k=INTER, recipe=(1, 32), num_groups=E_PER_RANK, disable_ue8m0_cast=False
    )
    l1_w, l2_w = dg.transform_weights_for_mega_moe(
        (w13_raw, s13_req), (w2_raw, s2_req), activation='swiglu', mma_type='fp8xfp4'
    )

    hbuf = dg.get_hierarchical_symm_buffer_for_mega_moe(
        dist.group.WORLD,
        num_experts=E_TOTAL,
        num_max_tokens_per_rank=MAX_T,
        num_topk=TOPK,
        hidden=H,
        intermediate_hidden=INTER,
        mma_type='fp8xfp4',
        activation='swiglu',
        node_size=node_size,
        use_gin=use_gin,
    )

    single_host = world_size <= torch.cuda.device_count()
    ref_buf = (
        dg.get_symm_buffer_for_mega_moe(
            dist.group.WORLD,
            num_experts=E_TOTAL,
            num_max_tokens_per_rank=MAX_T,
            num_topk=TOPK,
            hidden=H,
            intermediate_hidden=INTER,
            mma_type='fp8xfp4',
            activation='swiglu',
        )
        if single_host
        else None
    )

    sh_w = torch.randn((H, H), dtype=torch.bfloat16, device='cuda') * 0.02

    def shared_fn(inp: torch.Tensor) -> torch.Tensor:
        return F.linear(inp, sh_w)

    cases = [
        ('single_pass_bf16', [64] * world_size, True, False, False, False, False),
        ('single_pass_fp8_sh', [128] * world_size, True, False, False, True, True),
        ('pipe2_fp8_sh', [256] * world_size, False, True, True, True, True),
        ('ov1_fp8_sh', [256] * world_size, False, False, True, True, True),
        (
            'hetero_with_idle',
            [0 if r % 3 == 0 else (64 if r % 2 == 0 else 192) for r in range(world_size)],
            True,
            True,
            True,
            True,
            True,
        ),
    ]

    for name, counts, sp, pipe, ov, fp8_b, use_sh in cases:
        t = counts[rank]
        torch.manual_seed(1000 + rank)
        x = torch.randn((t, H), dtype=torch.bfloat16, device='cuda') * 0.5
        scores = torch.rand((t, E_TOTAL), device='cuda')
        vals, idx = (
            torch.topk(scores, TOPK, dim=-1)
            if t > 0
            else (
                torch.empty((0, TOPK), device='cuda'),
                torch.empty((0, TOPK), dtype=torch.int64, device='cuda'),
            )
        )
        w = (
            (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32)
            if t > 0
            else vals.to(torch.float32)
        )
        y_hier = torch.empty((t, H), dtype=torch.bfloat16, device='cuda')

        dg.hierarchical_fp8_fp4_mega_moe(
            y_hier,
            x,
            idx.to(torch.int32),
            w,
            l1_w,
            l2_w,
            hbuf,
            ep_counts=counts,
            shared_fn=shared_fn if use_sh else None,
            fp8_bwd=fp8_b,
            single_pass=sp,
            pipe=pipe,
            overlap=ov,
            recipe=(1, 1, 32),
        )
        torch.cuda.synchronize()
        assert torch.isfinite(y_hier).all(), f'{name}: non-finite output on rank {rank}'

        if ref_buf is not None:
            if t > 0:
                dg.mega_moe_pre_dispatch(
                    x,
                    idx.to(torch.int32),
                    w,
                    ref_buf.x,
                    ref_buf.x_sf,
                    ref_buf.topk_idx,
                    ref_buf.topk_weights,
                    num_tokens=t,
                    group_size=32,
                    mma_type='fp8xfp4',
                )
                y_ref = torch.empty((t, H), dtype=torch.bfloat16, device='cuda')
            else:
                ref_buf.topk_idx[:1].fill_(-1)
                ref_buf.topk_weights[:1].zero_()
                y_ref = torch.empty((1, H), dtype=torch.bfloat16, device='cuda')
            dg.fp8_fp4_mega_moe(
                y_ref, l1_w, l2_w, ref_buf, recipe=(1, 1, 32), global_num_tokens=sum(counts)
            )
            if t > 0:
                if use_sh:
                    y_ref.add_(shared_fn(x))
                cos = F.cosine_similarity(
                    y_hier.float().flatten(), y_ref.float().flatten(), dim=0
                ).item()
                assert cos > 0.999, f'{name} rank={rank}: cosine {cos:.6f} < 0.999'

        dist.barrier()
        if rank == 0:
            mode = 'GIN' if use_gin else 'NCCL'
            print(f'[PASS][{mode}] {name}', flush=True)

    hbuf.destroy()
    if ref_buf is not None:
        ref_buf.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    if 'RANK' in os.environ:
        test_distributed_hierarchical()
    else:
        test_cuda_helpers()
        print('[PASS] test_cuda_helpers')
