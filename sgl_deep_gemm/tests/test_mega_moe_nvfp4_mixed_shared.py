# End-to-end correctness & regression tests for mixed-precision shared experts
# (`fp8xfp8` MXFP8 and `bf16xbf16` BF16) combined with NVFP4/MXFP4 routed experts
# in SM10x Mega-MoE, plus:
#   - Fused single-pass `mega_moe_pre_dispatch` shared-expert staging
#   - 100%-masked routed tokens + shared experts (Combine async-proxy fence regression)
#   - Multi-iteration CUDA Graph capture/replay bitwise parity (L2-coherent scale/weight reads)
#
# Usage:
#   CUDA_VISIBLE_DEVICES=4,5,6,7 MASTER_PORT=29521 \
#       python3 sgl_deep_gemm/tests/test_mega_moe_nvfp4_mixed_shared.py --num-processes 4

import argparse
import sys
import torch
import torch.distributed as dist
import torch.nn.functional as F

import deep_gemm
from deep_gemm.testing import calc_diff
from deep_gemm.utils import (
    cast_to_ue4m3,
    per_token_cast_to_fp4,
    per_token_cast_to_fp8,
    transform_ue4m3_sf_into_required_layout,
)
from deep_gemm.utils.dist import dist_print, init_dist
from deep_gemm.utils.math import _quantize_to_fp4_e2m1


def _cast_nvfp4_with_gs(w: torch.Tensor, gs: torch.Tensor):
    m, n = w.shape
    v = w.view(m, -1, 16).float()
    gs = gs.reshape(-1, 1).expand(m, 1)
    sf = cast_to_ue4m3(v.abs().amax(dim=2) * (gs / 6.0))
    scale = torch.where(sf > 0, gs / sf, torch.zeros_like(sf))
    codes = _quantize_to_fp4_e2m1(v * scale.unsqueeze(2)).view(m, n)
    codes2 = codes.view(m, n // 2, 2)
    packed = (codes2[:, :, 0] & 0x0F) | ((codes2[:, :, 1] & 0x0F) << 4)
    return packed.contiguous(), sf


def _cast_grouped_nvfp4(w: torch.Tensor, gs_list):
    num_experts, n, k = w.shape
    packed = torch.empty((num_experts, n, k // 2), dtype=torch.int8, device=w.device)
    sf = torch.empty((num_experts, n, k // 16), dtype=torch.float, device=w.device)
    for e in range(num_experts):
        packed[e], sf[e] = _cast_nvfp4_with_gs(w[e], gs_list[e])
    return packed, transform_ue4m3_sf_into_required_layout(sf, n)


def _cast_grouped_mxfp4(w: torch.Tensor):
    num_experts, n, k = w.shape
    packed = torch.empty((num_experts, n, k // 2), dtype=torch.int8, device=w.device)
    sf = torch.empty((num_experts, n, k // 32), dtype=torch.float, device=w.device)
    for e in range(num_experts):
        packed[e], sf[e] = per_token_cast_to_fp4(w[e], use_ue8m0=True, gran_k=32)
    sf_tma = deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), num_experts)
    return packed, sf_tma


def _cast_2d_mxfp8(w: torch.Tensor):
    n, k = w.shape
    w_fp8, w_sf = per_token_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
    w_sf_tma = deep_gemm.transform_sf_into_required_layout(w_sf, n, k, (1, 32))
    return w_fp8, w_sf_tma


def _ref_moe(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_all: torch.Tensor,
    l2_all: torch.Tensor,
    shared_l1: torch.Tensor,
    shared_l2: torch.Tensor,
) -> torch.Tensor:
    """High-precision BF16/FP32 SwiGLU reference for routed + shared experts."""
    num_tokens, hidden = x.shape
    inter = l2_all.shape[-1]
    xf = x.float()
    out = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=x.device)

    # Routed experts
    num_experts = l1_all.shape[0]
    for e in range(num_experts):
        tok_idx, slot_idx = torch.where(topk_idx == e)
        if tok_idx.numel() == 0:
            continue
        xe = xf[tok_idx]
        h = xe @ l1_all[e].float().t()
        gate, up = h[:, :inter], h[:, inter:]
        act = F.silu(gate) * up * topk_weights[tok_idx, slot_idx].unsqueeze(-1)
        ye = act @ l2_all[e].float().t()
        out.index_add_(0, tok_idx, ye)

    # Shared experts (unweighted)
    if shared_l1 is not None:
        sh_inter = shared_l2.shape[-1]
        sh = xf @ shared_l1.float().t()
        s_gate, s_up = sh[:, :sh_inter], sh[:, sh_inter:]
        s_act = F.silu(s_gate) * s_up
        out = out + s_act @ shared_l2.float().t()

    return out.bfloat16()


def _run_case(
    rank_idx: int,
    num_ranks: int,
    group,
    *,
    routed_mma_type: str,
    shared_mma_type: str,
    num_tokens: int,
    num_max_tokens_per_rank: int,
    hidden: int,
    inter: int,
    num_experts: int,
    num_topk: int,
    num_shared_experts: int,
    use_alphas: bool = False,
    masked_ratio: float = 0.0,
    check_cuda_graph: bool = False,
):
    torch.manual_seed(2026 + rank_idx * 17 + num_tokens)
    num_local_experts = num_experts // num_ranks
    expert_lo = rank_idx * num_local_experts
    shared_inter = inter * num_shared_experts
    is_nvfp4 = routed_mma_type == 'nvfp4xnvfp4'
    gran_k = 16 if is_nvfp4 else 32

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        inter,
        num_shared_experts=num_shared_experts,
        mma_type=routed_mma_type,
        shared_mma_type=shared_mma_type,
    )

    # Verify dedicated shared_l1_acts allocation and dtype
    expected_shared_dtype = torch.float8_e4m3fn if shared_mma_type == 'fp8xfp8' else torch.bfloat16
    assert buffer.shared_l1_acts.dtype == expected_shared_dtype, \
        f'Expected shared_l1_acts dtype {expected_shared_dtype}, got {buffer.shared_l1_acts.dtype}'
    assert buffer.shared_l1_acts.data_ptr() != buffer.x.data_ptr(), \
        'Mixed-precision shared_l1_acts must not alias routed buffer.x'

    # Shared deterministic weights across all ranks so reference matches distributed execution
    torch.manual_seed(1337)
    scale_w = 0.25
    l1_all = (torch.randn((num_experts, inter * 2, hidden), device='cuda') * scale_w).bfloat16()
    l2_all = (torch.randn((num_experts, hidden, inter), device='cuda') * scale_w).bfloat16()
    shared_l1_bf16 = (torch.randn((shared_inter * 2, hidden), device='cuda') * scale_w).bfloat16()
    shared_l2_bf16 = (torch.randn((hidden, shared_inter), device='cuda') * scale_w).bfloat16()

    l1_local = l1_all[expert_lo:expert_lo + num_local_experts].contiguous()
    l2_local = l2_all[expert_lo:expert_lo + num_local_experts].contiguous()

    l1_alphas = l2_alphas = l2_act_scales = None
    if is_nvfp4:
        if use_alphas:
            gs_w1 = torch.pow(2.0, torch.arange(num_local_experts, device='cuda', dtype=torch.float) % 3 + 1.0)
            gs_w3 = torch.pow(2.0, (torch.arange(num_local_experts, device='cuda', dtype=torch.float) + 1) % 3 + 1.0)
            gs_w2 = torch.pow(2.0, (torch.arange(num_local_experts, device='cuda', dtype=torch.float) + 2) % 3 + 1.0)
            gs_in = torch.pow(2.0, torch.arange(num_local_experts, device='cuda', dtype=torch.float) % 2)
            l1_q = _cast_grouped_nvfp4(
                l1_local,
                [torch.cat([gs_w1[e].expand(inter), gs_w3[e].expand(inter)]) for e in range(num_local_experts)],
            )
            l2_q = _cast_grouped_nvfp4(
                l2_local,
                [gs_w2[e].expand(hidden) for e in range(num_local_experts)],
            )
            l1_alphas = torch.stack([1.0 / gs_w1, 1.0 / gs_w3], dim=1).contiguous()
            l2_alphas = (1.0 / (gs_w2 * gs_in)).contiguous()
            l2_act_scales = gs_in.contiguous()
        else:
            ones_l1 = [torch.ones(inter * 2, device='cuda') for _ in range(num_local_experts)]
            ones_l2 = [torch.ones(hidden, device='cuda') for _ in range(num_local_experts)]
            l1_q = _cast_grouped_nvfp4(l1_local, ones_l1)
            l2_q = _cast_grouped_nvfp4(l2_local, ones_l2)
    else:
        l1_q = _cast_grouped_mxfp4(l1_local)
        l2_q = _cast_grouped_mxfp4(l2_local)

    routed_l1_w, routed_l2_w = deep_gemm.transform_weights_for_mega_moe(
        l1_q, l2_q, 'swiglu', routed_mma_type)

    if shared_mma_type == 'fp8xfp8':
        sh_l1_w, sh_l2_w = deep_gemm.transform_weights_for_mega_moe(
            _cast_2d_mxfp8(shared_l1_bf16),
            _cast_2d_mxfp8(shared_l2_bf16),
            'swiglu',
            'fp8xfp8',
        )
    else:
        sh_l1_w, sh_l2_w = deep_gemm.transform_weights_for_mega_moe(
            shared_l1_bf16,
            shared_l2_bf16,
            'swiglu',
            'bf16xbf16',
        )

    torch.manual_seed(700 + rank_idx * 31 + num_tokens)
    x = (torch.randn((num_tokens, hidden), device='cuda') * 0.25).bfloat16()
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda')
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_weights = torch.softmax(topk_weights, dim=-1).contiguous()
    topk_idx = topk_idx.int().contiguous()
    if masked_ratio > 0.0:
        if masked_ratio >= 1.0:
            topk_idx.fill_(-1)
            topk_weights.zero_()
        else:
            mask = torch.rand_like(topk_weights) < masked_ratio
            topk_idx = torch.where(mask, torch.full_like(topk_idx, -1), topk_idx)
            topk_weights = torch.where(mask, torch.zeros_like(topk_weights), topk_weights)

    block_m = deep_gemm.get_block_m_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, routed_mma_type)

    def run_eager(x_in, idx_in, w_in):
        deep_gemm.mega_moe_pre_dispatch(
            x_in, idx_in, w_in,
            buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
            num_tokens=num_tokens, group_size=gran_k, mma_type=routed_mma_type,
            buf_x_scales=buffer.x_scales if is_nvfp4 else None,
            buf_shared_x=buffer.shared_l1_acts,
            buf_shared_x_sf=buffer.shared_l1_acts_sf if shared_mma_type == 'fp8xfp8' else None,
            shared_block_m=block_m if shared_mma_type == 'fp8xfp8' else 0,
        )
        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_fp4_mega_moe(
            y=y,
            l1_weights=routed_l1_w,
            l2_weights=routed_l2_w,
            sym_buffer=buffer,
            shared_l1_weights=sh_l1_w,
            shared_l2_weights=sh_l2_w,
            recipe=(1, 1, gran_k),
            activation='swiglu',
            fast_math=True,
            use_x_scales=is_nvfp4,
            l1_alphas=l1_alphas,
            l2_alphas=l2_alphas,
            l2_act_scales=l2_act_scales,
        )
        dist.barrier()
        torch.cuda.synchronize()
        return y

    y = run_eager(x, topk_idx, topk_weights)
    y_ref = _ref_moe(x, topk_idx, topk_weights, l1_all, l2_all, shared_l1_bf16, shared_l2_bf16)

    diff = calc_diff(y, y_ref)
    assert torch.isfinite(y).all(), f'Non-finite output for {routed_mma_type}+{shared_mma_type}'
    # Shared-only (masked_ratio=1.0) has no FP4 quantization noise at all -> tight tolerance!
    if masked_ratio >= 1.0:
        tol = 5e-4 if shared_mma_type == 'bf16xbf16' else 5e-3
    else:
        tol = 2.5e-2 if is_nvfp4 else 4.5e-2
    assert diff < tol, (
        f'[{routed_mma_type}+{shared_mma_type} M={num_tokens} BM={block_m} mask={masked_ratio}] '
        f'calc_diff={diff:.6f} >= {tol}'
    )

    graph_msg = ''
    if check_cuda_graph:
        g_x = x.clone()
        g_idx = topk_idx.clone()
        g_w = topk_weights.clone()
        g_y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')

        # Warmup on side stream before capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                deep_gemm.mega_moe_pre_dispatch(
                    g_x, g_idx, g_w,
                    buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                    num_tokens=num_tokens, group_size=gran_k, mma_type=routed_mma_type,
                    buf_x_scales=buffer.x_scales if is_nvfp4 else None,
                    buf_shared_x=buffer.shared_l1_acts,
                    buf_shared_x_sf=buffer.shared_l1_acts_sf if shared_mma_type == 'fp8xfp8' else None,
                    shared_block_m=block_m if shared_mma_type == 'fp8xfp8' else 0,
                )
                deep_gemm.fp8_fp4_mega_moe(
                    y=g_y, l1_weights=routed_l1_w, l2_weights=routed_l2_w,
                    sym_buffer=buffer, shared_l1_weights=sh_l1_w, shared_l2_weights=sh_l2_w,
                    recipe=(1, 1, gran_k), activation='swiglu', fast_math=True,
                    use_x_scales=is_nvfp4, l1_alphas=l1_alphas, l2_alphas=l2_alphas,
                    l2_act_scales=l2_act_scales,
                )
        torch.cuda.current_stream().wait_stream(s)
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            deep_gemm.mega_moe_pre_dispatch(
                g_x, g_idx, g_w,
                buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                num_tokens=num_tokens, group_size=gran_k, mma_type=routed_mma_type,
                buf_x_scales=buffer.x_scales if is_nvfp4 else None,
                buf_shared_x=buffer.shared_l1_acts,
                buf_shared_x_sf=buffer.shared_l1_acts_sf if shared_mma_type == 'fp8xfp8' else None,
                shared_block_m=block_m if shared_mma_type == 'fp8xfp8' else 0,
            )
            deep_gemm.fp8_fp4_mega_moe(
                y=g_y, l1_weights=routed_l1_w, l2_weights=routed_l2_w,
                sym_buffer=buffer, shared_l1_weights=sh_l1_w, shared_l2_weights=sh_l2_w,
                recipe=(1, 1, gran_k), activation='swiglu', fast_math=True,
                use_x_scales=is_nvfp4, l1_alphas=l1_alphas, l2_alphas=l2_alphas,
                l2_act_scales=l2_act_scales,
            )
        torch.cuda.synchronize()
        dist.barrier()

        # Replay with 3 fresh random inputs (exercises P0-2 L2-coherent scale/weight reads!)
        for it in range(3):
            torch.manual_seed(9000 + it * 100 + rank_idx)
            x2 = (torch.randn((num_tokens, hidden), device='cuda') * (0.2 + 0.1 * it)).bfloat16()
            sc2 = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda')
            w2, idx2 = torch.topk(sc2, num_topk, dim=-1, largest=True, sorted=False)
            w2 = torch.softmax(w2, dim=-1).contiguous()
            idx2 = idx2.int().contiguous()
            y_eager2 = run_eager(x2, idx2, w2)
            g_x.copy_(x2)
            g_idx.copy_(idx2)
            g_w.copy_(w2)
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            dist.barrier()
            assert torch.equal(g_y, y_eager2), (
                f'CUDA Graph replay #{it} mismatch vs eager: max |d| = '
                f'{(g_y.float() - y_eager2.float()).abs().max().item():.3e}'
            )
        graph_msg = ' + CUDAGraph 3x bitwise OK'

    dist_print(
        f'  PASS  [{routed_mma_type} + {shared_mma_type} SE] '
        f'M={num_tokens:4d} BM={block_m:3d} H={hidden} I={inter} S={num_shared_experts} '
        f'alphas={int(use_alphas)} mask={masked_ratio:.1f} '
        f'diff={diff:.6f} (< {tol}){graph_msg}',
        once_in_node=True,
    )
    dist.barrier()
    buffer.destroy()


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    deep_gemm.use_deterministic_algorithms(True)

    # 1. NVFP4 + MXFP8 SE across decode/prefill block sizes (BM=16, 64, 128, 192 -> triggers SM103 K=96)
    for m, use_alphas, graph in (
        (16, True, True),
        (128, True, False),
        (512, True, False),
        (1024, True, True),
    ):
        _run_case(
            rank_idx, num_ranks, group,
            routed_mma_type='nvfp4xnvfp4', shared_mma_type='fp8xfp8',
            num_tokens=m, num_max_tokens_per_rank=1920,
            hidden=args.hidden, inter=args.intermediate_hidden,
            num_experts=args.num_experts, num_topk=args.num_topk,
            num_shared_experts=args.num_shared_experts,
            use_alphas=use_alphas, check_cuda_graph=graph,
        )

    # 2. NVFP4 + BF16 SE across decode/prefill + CUDA Graph
    for m, graph in ((16, True), (128, False), (1024, True)):
        _run_case(
            rank_idx, num_ranks, group,
            routed_mma_type='nvfp4xnvfp4', shared_mma_type='bf16xbf16',
            num_tokens=m, num_max_tokens_per_rank=1920,
            hidden=args.hidden, inter=args.intermediate_hidden,
            num_experts=args.num_experts, num_topk=args.num_topk,
            num_shared_experts=args.num_shared_experts,
            use_alphas=True, check_cuda_graph=graph,
        )

    # 3. P0-1 regression: 100%-masked routed tokens + MXFP8/BF16 shared experts
    for sh_type in ('fp8xfp8', 'bf16xbf16'):
        _run_case(
            rank_idx, num_ranks, group,
            routed_mma_type='nvfp4xnvfp4', shared_mma_type=sh_type,
            num_tokens=128, num_max_tokens_per_rank=1920,
            hidden=args.hidden, inter=args.intermediate_hidden,
            num_experts=args.num_experts, num_topk=args.num_topk,
            num_shared_experts=args.num_shared_experts,
            masked_ratio=1.0,
        )

    # 4. MXFP4 routed + MXFP8 & BF16 shared experts
    for sh_type in ('fp8xfp8', 'bf16xbf16'):
        _run_case(
            rank_idx, num_ranks, group,
            routed_mma_type='mxf4xmxf4', shared_mma_type=sh_type,
            num_tokens=256, num_max_tokens_per_rank=1920,
            hidden=args.hidden, inter=args.intermediate_hidden,
            num_experts=args.num_experts, num_topk=args.num_topk,
            num_shared_experts=args.num_shared_experts,
        )

    # 5. Large MoE shape (H=5120, I=2304, K=6, S=1, M=4096, BM=192) on SM103 K=96 + MXFP8 SE
    if args.run_large_shape:
        _run_case(
            rank_idx, num_ranks, group,
            routed_mma_type='nvfp4xnvfp4', shared_mma_type='fp8xfp8',
            num_tokens=4096, num_max_tokens_per_rank=4096,
            hidden=5120, inter=2304,
            num_experts=max(32, num_ranks * 8), num_topk=6,
            num_shared_experts=1,
            use_alphas=True, check_cuda_graph=True,
        )

    dist_print('OK', once_in_node=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=4)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--intermediate-hidden', type=int, default=512)
    parser.add_argument('--num-experts', type=int, default=16)
    parser.add_argument('--num-topk', type=int, default=4)
    parser.add_argument('--num-shared-experts', type=int, default=1)
    parser.add_argument('--run-large-shape', action='store_true')
    args = parser.parse_args()
    assert args.num_experts % args.num_processes == 0
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
    sys.exit(0)
