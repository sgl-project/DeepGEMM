"""Correctness and validation tests for MegaMoE combine epilogue (residual add, RMSNorm offset, MXFP8)."""

import argparse
import os
import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils.dist import init_dist
from deep_gemm.utils.math import transform_ue4m3_sf_into_required_layout


def _dequant_swizzled_mxfp8(q: torch.Tensor, sf_4d: torch.Tensor) -> torch.Tensor:
    m, h = q.shape
    rows = torch.arange(m, device=q.device)
    packed = sf_4d[rows >> 7, :, rows & 31, (rows >> 5) & 3].contiguous()
    exps = packed.view(torch.uint8).reshape(m, h // 32)
    scale = (exps.to(torch.int32) << 23).view(torch.float32)
    return (q.float().reshape(m, h // 32, 32) * scale.unsqueeze(-1)).reshape(m, h)


def _dequant_mn_major_mxfp8(q: torch.Tensor, sf_2d: torch.Tensor) -> torch.Tensor:
    m, h = q.shape
    packed = sf_2d.contiguous()
    exps = packed.view(torch.uint8).reshape(m, h // 32)
    scale = (exps.to(torch.int32) << 23).view(torch.float32)
    return (q.float().reshape(m, h // 32, 32) * scale.unsqueeze(-1)).reshape(m, h)


def _ref_mxfp8_quant(x_bf16: torch.Tensor) -> torch.Tensor:
    m, h = x_bf16.shape
    x = x_bf16.float().reshape(m, h // 32, 32)
    amax = x.abs().amax(dim=-1).clamp_min(1e-10)
    u = (amax / 448.0).view(torch.int32)
    exp = ((u >> 23) & 0xFF) + ((u & 0x7FFFFF) != 0)
    qs = ((254 - exp) << 23).view(torch.float32)
    q = (x * qs.unsqueeze(-1)).to(torch.float8_e4m3fn)
    scale = (exp << 23).view(torch.float32)
    return (q.float() * scale.unsqueeze(-1)).reshape(m, h)


def _assert_raises_match(exc_type, substr: str, fn):
    try:
        fn()
    except exc_type as e:
        assert substr in str(e), f'Expected {substr!r} in error message, got: {e}'
        return
    raise AssertionError(f'Expected {exc_type.__name__} matching {substr!r}')


def _run_rank(local_rank: int, num_local_ranks: int, hidden_sizes: tuple[int, ...]):
    rank, world, group = init_dist(local_rank, num_local_ranks)
    device = torch.device('cuda', local_rank)

    num_experts_per_rank = 8
    num_experts = num_experts_per_rank * world
    intermediate_hidden = 1024
    num_topk = 4

    for hidden in hidden_sizes:
        buf = deep_gemm.get_symm_buffer_for_mega_moe(
            group,
            num_experts=num_experts,
            num_max_tokens_per_rank=256,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_shared_experts=0,
            mma_type='nvfp4xnvfp4',
            activation='swigluoai',
        )
        torch.manual_seed(1234 + rank)
        w13 = torch.randint(-128, 127, (num_experts_per_rank, 2 * intermediate_hidden, hidden // 2),
                            dtype=torch.int8, device=device)
        w13_sf = transform_ue4m3_sf_into_required_layout(
            torch.randint(1, 100, (num_experts_per_rank, 2 * intermediate_hidden, hidden // 16),
                          dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            2 * intermediate_hidden,
        )
        w2 = torch.randint(-128, 127, (num_experts_per_rank, hidden, intermediate_hidden // 2),
                           dtype=torch.int8, device=device)
        w2_sf = transform_ue4m3_sf_into_required_layout(
            torch.randint(1, 100, (num_experts_per_rank, hidden, intermediate_hidden // 16),
                          dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            hidden,
        )
        l1_a = torch.full((num_experts_per_rank, 2), 1e-3, dtype=torch.float32, device=device)
        l2_a = torch.full((num_experts_per_rank,), 1e-3, dtype=torch.float32, device=device)
        l2_as = torch.ones((num_experts_per_rank,), dtype=torch.float32, device=device)
        rms_w = (torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.1).contiguous()
        eps = 1e-6

        common = dict(
            recipe=(1, 1, 16),
            activation='swigluoai',
            activation_clamp=7.0,
            fast_math=True,
            use_x_scales=True,
            l1_alphas=l1_a,
            l2_alphas=l2_a,
            l2_act_scales=l2_as,
        )

        # Test T=0 and non-128-aligned token counts (partial 128-row scale tiles)
        for num_tokens in (0, 1, 33, 130):
            x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device)
            res = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device)
            extra = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
            topk_ids = torch.randint(0, num_experts, (num_tokens, num_topk), dtype=torch.int32, device=device)
            topk_w = torch.full((num_tokens, num_topk), 0.25, dtype=torch.float32, device=device)
            if num_tokens > 0:
                deep_gemm.mega_moe_pre_dispatch(
                    x, topk_ids, topk_w, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
                    num_tokens=num_tokens, group_size=16, mma_type='nvfp4xnvfp4', buf_x_scales=buf.x_scales,
                )

            # 1. Baseline combined BF16 output
            y_base = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
            deep_gemm.fp8_fp4_mega_moe(y_base, (w13, w13_sf), (w2, w2_sf), buf,
                                       global_num_tokens=num_tokens * world, **common)

            # 2. BF16 + RMSNorm via backward-compatible kwargs (regression for direct __ldg path)
            y_rms = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
            deep_gemm.fp8_fp4_mega_moe(y_rms, (w13, w13_sf), (w2, w2_sf), buf,
                                       rms_weights=rms_w, rms_eps=eps,
                                       global_num_tokens=num_tokens * world, **common)
            if num_tokens > 0:
                inv_rms = torch.rsqrt(y_base.float().pow(2).mean(dim=-1, keepdim=True) + eps)
                ref_rms = (y_base.float() * inv_rms * rms_w.float()).to(torch.bfloat16)
                torch.testing.assert_close(y_rms, ref_rms, atol=2e-2, rtol=2e-2)

            # 3. BF16 + residual + extra_residual + RMSNorm offset (without residual_out)
            y_res_bf16 = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
            deep_gemm.fp8_fp4_mega_moe(
                y_res_bf16, (w13, w13_sf), (w2, w2_sf), buf,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(
                    rms_weights=rms_w, rms_eps=eps, rms_weight_offset=1.0,
                    residual=res, extra_residual=extra,
                ),
                global_num_tokens=num_tokens * world, **common,
            )
            if num_tokens > 0:
                sum3 = (y_base.float() + extra.float()).to(torch.bfloat16).float() + res.float()
                inv_rms = torch.rsqrt(sum3.pow(2).mean(dim=-1, keepdim=True) + eps)
                ref_res_bf16 = (sum3 * inv_rms * (rms_w.float() + 1.0)).to(torch.bfloat16)
                torch.testing.assert_close(y_res_bf16, ref_res_bf16, atol=2e-2, rtol=2e-2)

            # 4. MXFP8 without RMSNorm or residual (covers `not kWithRMSNorm` staging branch)
            y_fp8_no_rms = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
            y_sf_no_rms = torch.zeros(((num_tokens + 127) // 128, hidden // 128, 32, 4),
                                      dtype=torch.int32, device=device)
            deep_gemm.fp8_fp4_mega_moe(
                y_fp8_no_rms, (w13, w13_sf), (w2, w2_sf), buf,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(y_sf=y_sf_no_rms),
                global_num_tokens=num_tokens * world, **common,
            )
            if num_tokens > 0:
                dq_ref = _ref_mxfp8_quant(y_base)
                dq_got = _dequant_swizzled_mxfp8(y_fp8_no_rms, y_sf_no_rms)
                rel = ((dq_got - dq_ref).norm() / dq_ref.norm().clamp_min(1e-12)).item()
                assert rel < 1e-2, f'MXFP8 (no RMS) rel diff {rel:.4e} at H={hidden}, T={num_tokens}'

            # 5. MXFP8 + RMSNorm without residual
            y_fp8_rms = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
            y_sf_rms = torch.zeros(((num_tokens + 127) // 128, hidden // 128, 32, 4),
                                   dtype=torch.int32, device=device)
            deep_gemm.fp8_fp4_mega_moe(
                y_fp8_rms, (w13, w13_sf), (w2, w2_sf), buf,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(
                    rms_weights=rms_w, rms_eps=eps, rms_weight_offset=1.0, y_sf=y_sf_rms,
                ),
                global_num_tokens=num_tokens * world, **common,
            )
            if num_tokens > 0:
                inv_rms = torch.rsqrt(y_base.float().pow(2).mean(dim=-1, keepdim=True) + eps)
                norm_bf16 = (y_base.float() * inv_rms * (rms_w.float() + 1.0)).to(torch.bfloat16)
                dq_ref = _ref_mxfp8_quant(norm_bf16)
                dq_got = _dequant_swizzled_mxfp8(y_fp8_rms, y_sf_rms)
                rel = ((dq_got - dq_ref).norm() / dq_ref.norm().clamp_min(1e-12)).item()
                assert rel < 1e-2, f'MXFP8+RMS (no res) rel diff {rel:.4e} at H={hidden}, T={num_tokens}'

            # 6. Fused residual + extra_residual + residual_out (out-of-place) + RMSNorm offset + MXFP8 4D swizzled
            res_out = torch.empty_like(res)
            y_fp8_4d = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
            y_sf_4d = torch.zeros(((num_tokens + 127) // 128, hidden // 128, 32, 4),
                                  dtype=torch.int32, device=device)
            deep_gemm.fp8_fp4_mega_moe(
                y_fp8_4d, (w13, w13_sf), (w2, w2_sf), buf,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(
                    rms_weights=rms_w, rms_eps=eps, rms_weight_offset=1.0,
                    residual=res, extra_residual=extra, residual_out=res_out, y_sf=y_sf_4d,
                ),
                global_num_tokens=num_tokens * world, **common,
            )
            if num_tokens > 0:
                sum3 = (y_base.float() + extra.float()).to(torch.bfloat16).float() + res.float()
                ref_res_out = sum3.to(torch.bfloat16)
                assert torch.equal(res_out, ref_res_out), f'res_out mismatch at H={hidden}, T={num_tokens}'
                inv_rms = torch.rsqrt(sum3.pow(2).mean(dim=-1, keepdim=True) + eps)
                norm_bf16 = (sum3 * inv_rms * (rms_w.float() + 1.0)).to(torch.bfloat16)
                dq_ref = _ref_mxfp8_quant(norm_bf16)
                dq_got = _dequant_swizzled_mxfp8(y_fp8_4d, y_sf_4d)
                rel = ((dq_got - dq_ref).norm() / dq_ref.norm().clamp_min(1e-12)).item()
                assert rel < 1e-2, f'4D swizzled MXFP8 rel diff {rel:.4e} at H={hidden}, T={num_tokens}'

            # 7. In-place residual_out is residual + MXFP8 2D MN-major scale layout
            res_inplace = res.clone()
            y_fp8_2d = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
            y_sf_2d = torch.zeros((hidden // 128, max(num_tokens, 1)), dtype=torch.int32, device=device).T[:num_tokens]
            deep_gemm.fp8_fp4_mega_moe(
                y_fp8_2d, (w13, w13_sf), (w2, w2_sf), buf,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(
                    rms_weights=rms_w, rms_eps=eps, rms_weight_offset=1.0,
                    residual=res_inplace, residual_out=res_inplace, y_sf=y_sf_2d,
                ),
                global_num_tokens=num_tokens * world, **common,
            )
            if num_tokens > 0:
                sum2 = y_base.float() + res.float()
                assert torch.equal(res_inplace, sum2.to(torch.bfloat16)), (
                    f'in-place res_out mismatch at H={hidden}, T={num_tokens}'
                )
                inv_rms = torch.rsqrt(sum2.pow(2).mean(dim=-1, keepdim=True) + eps)
                norm_bf16 = (sum2 * inv_rms * (rms_w.float() + 1.0)).to(torch.bfloat16)
                dq_ref = _ref_mxfp8_quant(norm_bf16)
                dq_got = _dequant_mn_major_mxfp8(y_fp8_2d, y_sf_2d)
                rel = ((dq_got - dq_ref).norm() / dq_ref.norm().clamp_min(1e-12)).item()
                assert rel < 1e-2, f'2D MN-major MXFP8 rel diff {rel:.4e} at H={hidden}, T={num_tokens}'

        # 8. Host validation error paths (match exact failed condition in message)
        y_err = torch.empty((4, hidden), dtype=torch.bfloat16, device=device)
        res_err = torch.empty((4, hidden), dtype=torch.bfloat16, device=device)

        _assert_raises_match(
            ValueError, 'not both',
            lambda: deep_gemm.fp8_fp4_mega_moe(
                y_err, (w13, w13_sf), (w2, w2_sf), buf,
                rms_weights=rms_w, rms_eps=eps,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(rms_weights=rms_w, rms_eps=eps),
                **common,
            ),
        )
        _assert_raises_match(
            ValueError, 'rms_weight_offset',
            lambda: deep_gemm.fp8_fp4_mega_moe(
                y_err, (w13, w13_sf), (w2, w2_sf), buf,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(rms_weight_offset=1.0),
                **common,
            ),
        )

        # Misaligned rms_weights (4-byte aligned, not 16-byte aligned)
        rms_w_unaligned = torch.randn(hidden + 2, dtype=torch.bfloat16, device=device)[2:]
        _assert_raises_match(
            RuntimeError, '% 16 == 0',
            lambda: deep_gemm.fp8_fp4_mega_moe(
                y_err, (w13, w13_sf), (w2, w2_sf), buf,
                combine_epilogue=deep_gemm.MegaMoECombineEpilogue(rms_weights=rms_w_unaligned, rms_eps=eps),
                **common,
            ),
        )

        # DG_USE_FP8_COMBINE=1 rejected with residual or MXFP8 y
        prev_fp8_combine = os.environ.get('DG_USE_FP8_COMBINE')
        os.environ['DG_USE_FP8_COMBINE'] = '1'
        try:
            _assert_raises_match(
                RuntimeError, 'use_fp8_combine',
                lambda: deep_gemm.fp8_fp4_mega_moe(
                    y_err, (w13, w13_sf), (w2, w2_sf), buf,
                    combine_epilogue=deep_gemm.MegaMoECombineEpilogue(residual=res_err),
                    **common,
                ),
            )
            y_fp8_err = torch.empty((4, hidden), dtype=torch.float8_e4m3fn, device=device)
            y_sf_err = torch.zeros((1, hidden // 128, 32, 4), dtype=torch.int32, device=device)
            _assert_raises_match(
                RuntimeError, 'use_fp8_combine',
                lambda: deep_gemm.fp8_fp4_mega_moe(
                    y_fp8_err, (w13, w13_sf), (w2, w2_sf), buf,
                    combine_epilogue=deep_gemm.MegaMoECombineEpilogue(y_sf=y_sf_err),
                    **common,
                ),
            )
        finally:
            if prev_fp8_combine is None:
                os.environ.pop('DG_USE_FP8_COMBINE', None)
            else:
                os.environ['DG_USE_FP8_COMBINE'] = prev_fp8_combine

        if rank == 0:
            print(f'PASSED combine epilogue test for H={hidden}', flush=True)
        buf.destroy()

    deep_gemm.destroy_localizer()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test MegaMoE combine epilogue')
    parser.add_argument('--num-processes', type=int, default=4)
    args = parser.parse_args()
    torch.multiprocessing.spawn(_run_rank, args=(args.num_processes, (4096, 7168)), nprocs=args.num_processes)
