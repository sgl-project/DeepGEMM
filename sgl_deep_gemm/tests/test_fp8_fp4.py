import os
import random
import re
import sys
import tempfile

import torch

import deep_gemm
from deep_gemm.utils import align, ceil_div, pack_ue8m0_to_int
from deep_gemm.testing import (
    assert_bitwise_equal,
    bench_kineto,
    calc_diff, count_bytes,
    get_arch_major
)
from utils import (
    add_sf_k_padding, assert_direct_output_matches_fp32_accumulation,
    assert_stochastic_bf16_matches_fp32_accumulation,
    assert_psum_zero_padding, convert_to_fp8, make_cublas_gemm,
)

from generators import (
    KernelType, MajorTypeAB, QuantConfig, get_ue8m0_usage,
    enumerate_normal, enumerate_m_grouped_contiguous, enumerate_m_grouped_masked, enumerate_k_grouped_contiguous,
    enumerate_k_grouped_contiguous_test_variants,
    generate_normal, generate_m_grouped_contiguous, generate_m_grouped_masked, generate_k_grouped_contiguous,
)


def test_gemm() -> None:
    print('Testing GEMM:')
    use_alpha_options = (False, True) if get_arch_major() == 10 else (False,)
    test_sf_k_padding = get_arch_major() == 10
    for kernel_type, quant_config, m, n, k, major_a, major_b, accumulate, out_dtype, scores in \
            enumerate_normal(torch.float8_e4m3fn, collect_cublas_scores=True):
        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'
        out_opt    = 'FP32' if out_dtype == torch.float else 'BF16'
        acc_opt    = f'acc={int(accumulate)}'
        kernel_opt = f'1D1D' if kernel_type.is_1d1d() else '1D2D'
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
        recipe, recipe_a, recipe_b = quant_config.get_recipes(is_wgrad=(kernel_type.is_1d1d() and accumulate))

        for test_alias in (False, True):
            for use_alpha in use_alpha_options:
                alpha = random.uniform(-1.0, 1.0) if use_alpha else None
                a, b, c, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype,
                                                     kernel_type, use_ue8m0=use_ue8m0,
                                                     quant_config=quant_config, alpha=alpha)
                func_name = f'fp8_fp4_gemm_{major_opt.lower() if test_alias else "nt"}'
                if test_alias:
                    a = a if major_a.is_k_major() else (a[0].T, a[1].T)
                    b = b if major_b.is_k_major() else (b[0].T, b[1].T)
                    assert a[0].is_contiguous() and b[0].is_contiguous()
                getattr(deep_gemm, func_name)(a, b, d, c=c, disable_ue8m0_cast=disable_ue8m0_cast,
                                              recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b, alpha=alpha)
                diff = calc_diff(d, ref_d)
                assert diff < quant_config.max_diff(), (f'{m=}, {n=}, {k=}, {kernel_opt}, {major_opt=}, '
                                                        f'{accumulate=}, {out_dtype=}, {use_alpha=}, {alpha=}, '
                                                        f'{diff:.5f}, alias={test_alias}')

        a, b, c, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type, use_ue8m0=use_ue8m0, quant_config=quant_config)
        if get_arch_major() == 10 and not accumulate and out_dtype == torch.bfloat16:
            d_sr = torch.empty_like(d)
            deep_gemm.fp8_fp4_gemm_nt(a, b, d_sr, disable_ue8m0_cast=disable_ue8m0_cast,
                                      recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b,
                                      epilogue=deep_gemm.epilogue.BF16StochasticRounding())
            assert_stochastic_bf16_matches_fp32_accumulation(
                d_sr,
                lambda output, accumulator: deep_gemm.fp8_fp4_gemm_nt(
                    a, b, output, c=accumulator, disable_ue8m0_cast=disable_ue8m0_cast,
                    recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b),
                f'FP8/FP4 GEMM stochastic rounding, {m=}, {n=}, {k=}, {kernel_opt}, {major_opt=}')
        initial_d = d.clone()
        def test_func(a_=a, b_=b, d_=d):
            deep_gemm.fp8_fp4_gemm_nt(a_, b_, d_, c=d_ if accumulate else None,
                                       disable_ue8m0_cast=disable_ue8m0_cast,
                                       recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)
        equivalent_d = d.clone()
        test_func(d_=equivalent_d)
        # Bitwise deterministic test
        for _ in range(20):
            d.copy_(initial_d)
            test_func()
            assert torch.equal(d, equivalent_d), f'{m=}, {n=}, {k=}, {accumulate=}'
        if test_sf_k_padding and use_ue8m0 and not accumulate:
            packed_a = deep_gemm.transform_sf_into_required_layout(a[1], m, k, (1, quant_config.gran_k_a))
            gran_mn_b = 1 if quant_config.is_fp4_b else quant_config.gran_k_b
            packed_b = deep_gemm.transform_sf_into_required_layout(b[1], n, k, (gran_mn_b, quant_config.gran_k_b))
            strided_a = a[0], add_sf_k_padding(packed_a, padding=4)
            strided_b = b[0], add_sf_k_padding(packed_b, padding=4)
            strided_d = initial_d.clone()
            deep_gemm.fp8_fp4_gemm_nt(
                strided_a, strided_b, strided_d,
                recipe_a=(1, quant_config.gran_k_a), recipe_b=(1, quant_config.gran_k_b))
            assert_bitwise_equal(strided_d, equivalent_d, 'packed SF K-stride')
            test_sf_k_padding = False
        if quant_config.is_fp4_a or quant_config.is_fp4_b:
            equivalent_fp8_d = initial_d.clone()
            test_func(convert_to_fp8(a), convert_to_fp8(b), equivalent_fp8_d)
            # FP4 and converted FP8 have different UMMA_K, but BF16 outputs are usually bitwise identical.
            assert calc_diff(equivalent_d, equivalent_fp8_d) < 1e-14, (f'FP4/FP8 mismatch: {m=}, {n=}, {k=}, '
                                                                      f'{accumulate=}')
        t = bench_kineto(test_func, 'gemm_', suppress_kineto_output=True)
        cublas_t = 0
        if get_arch_major() != 12:
            cublas_func = make_cublas_gemm(a, b, d, c)
            cublas_times = bench_kineto(cublas_func, ('nvjet', 'bstensorop', 'splitKreduce'),
                                        suppress_kineto_output=True, with_multiple_kernels=True)
            cublas_t = sum(cublas_times)
        if cublas_t > 0:
            scores.append(cublas_t / t)
        print(f' > Perf (m={m:6}, n={n:6}, k={k:6}, {kernel_opt}, layout={major_opt}, {out_opt}, {acc_opt}): '
              f'{t * 1e6:6.1f} us | {2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{(count_bytes(a, b, d) + count_bytes(c) * int(accumulate)) / 1e9 / t:4.0f} GB/s | '
              f'{cublas_t / t:.2f}x cuBLAS speedup')


def test_m_grouped_gemm_contiguous() -> None:
    print('Testing m-grouped contiguous GEMM:')

    for kernel_type, quant_config, num_groups, expected_m_per_group, n, k, major_a, major_b, use_psum_layout, ensure_zero_padding in enumerate_m_grouped_contiguous(dtype=torch.float8_e4m3fn):
        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'
        kernel_opt = f'1D1D' if kernel_type.is_1d1d() else '1D2D'
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
        recipe, recipe_a, recipe_b = quant_config.get_recipes()

        # Select best alignment
        alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout(int(expected_m_per_group * 1.2))
        deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)

        for test_alias in (False, True):
            m, a, b, grouped_layout, d, ref_d, valid_mask = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b,
                                                                                          use_ue8m0=use_ue8m0, use_psum_layout=use_psum_layout,
                                                                                          quant_config=quant_config)
            func_name = f"m_grouped_fp8_fp4_gemm_{(major_opt.lower() if test_alias else 'nt')}_contiguous"
            if test_alias:
                assert major_a.is_k_major()
                b = b if major_b.is_k_major() else (b[0].mT, b[1].mT)
                assert a[0].is_contiguous() and b[0].is_contiguous()
            def test_func(a_=a, b_=b, d_=d):
                getattr(deep_gemm, func_name)(a_, b_, d_, grouped_layout, disable_ue8m0_cast=disable_ue8m0_cast,
                                              use_psum_layout=use_psum_layout, ensure_zero_padding=ensure_zero_padding,
                                              recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)
            equivalent_d = d.clone()
            test_func(d_=equivalent_d)
            # Bitwise deterministic test
            for _ in range(20):
                test_func()
                assert torch.equal(d[valid_mask], equivalent_d[valid_mask]), f'{m=}, {n=}, {k=}, alias={test_alias}'
            if quant_config.is_fp4_a or quant_config.is_fp4_b:
                equivalent_fp8_d = d.clone()
                test_func(convert_to_fp8(a), convert_to_fp8(b), equivalent_fp8_d)
                # FP4 and converted FP8 have different UMMA_K, but BF16 outputs are usually bitwise identical.
                assert calc_diff(equivalent_d[valid_mask], equivalent_fp8_d[valid_mask]) < 1e-14, (
                    f'FP4/FP8 mismatch: {m=}, {n=}, {k=}, alias={test_alias}')
            diff = calc_diff(d[valid_mask], ref_d[valid_mask])
            assert diff < quant_config.max_diff(), (f'{m=}, {n=}, {k=}, {major_opt}, {kernel_opt}, '
                                                    f'{diff:.5f}, alias={test_alias}, {ensure_zero_padding=}')
            if use_psum_layout and ensure_zero_padding:
                assert_psum_zero_padding(a, d, grouped_layout, 'FP8/FP4')
        m, a, b, grouped_layout, d, ref_d, valid_mask = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b,
                                                                          use_ue8m0=use_ue8m0, use_psum_layout=use_psum_layout,
                                                                          quant_config=quant_config)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(a, b, d, grouped_layout, disable_ue8m0_cast=disable_ue8m0_cast, use_psum_layout=use_psum_layout,
                                                           ensure_zero_padding=ensure_zero_padding,
                                                           recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)

        t = bench_kineto(test_func, 'gemm_', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=}, m={m:5}, n={n:6}, k={k:5}, {kernel_opt}, layout={major_opt}, '
              f'psum={use_psum_layout}, zero_pad={ensure_zero_padding}): '
              f'{t * 1e6:4.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{count_bytes(a, b, d) / 1e9 / t:4.0f} GB/s')
    print()


def test_m_grouped_gemm_masked() -> None:
    print('Testing m-grouped masked GEMM:')

    # TODO: when the actual `m` is greater than `expected_m_per_group`, efficiency may significantly decrease.
    for kernel_type, quant_config, num_groups, max_m, expected_m_per_group, n, k, use_psum_layout in enumerate_m_grouped_masked(torch.float8_e4m3fn):
        kernel_opt = f'1D1D' if kernel_type.is_1d1d() else '1D2D'
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
        recipe, recipe_a, recipe_b = quant_config.get_recipes()

        num_tests = 8
        sum_t, max_t = 0, 0
        sum_ops, sum_bytes = 0, 0
        expected_m = int(expected_m_per_group * 1.2)

        # Select best alignment
        alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout(expected_m)
        deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)

        for i in range(num_tests):
            a, b, grouped_layout, d, ref_d, valid_mask = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, k,
                                                                                   use_ue8m0=use_ue8m0, use_psum_layout=use_psum_layout,
                                                                                   quant_config=quant_config)
            def test_func(a_=a, b_=b, d_=d):
                common = dict(disable_ue8m0_cast=disable_ue8m0_cast, recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)
                if use_psum_layout:
                    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(a_, b_, d_, grouped_layout,
                                                                   use_psum_layout=True, expected_m_for_psum_layout=expected_m, **common)
                else:
                    deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked(a_, b_, d_, grouped_layout, expected_m, **common)

            equivalent_d = d.clone()
            test_func(d_=equivalent_d)
            # Bitwise deterministic test
            for _ in range(20):
                test_func()
                assert torch.equal(d[valid_mask], equivalent_d[valid_mask]), f'{max_m=}, {n=}, {k=}'
            if quant_config.is_fp4_a or quant_config.is_fp4_b:
                equivalent_fp8_d = d.clone()
                test_func(convert_to_fp8(a), convert_to_fp8(b), equivalent_fp8_d)
                # FP4 and converted FP8 have different UMMA_K, but BF16 outputs are usually bitwise identical.
                assert calc_diff(equivalent_d[valid_mask], equivalent_fp8_d[valid_mask]) < 1e-14, (
                    f'FP4/FP8 mismatch: {max_m=}, {n=}, {k=}, {num_groups=}')
            diff = calc_diff(d[valid_mask], ref_d[valid_mask])
            assert diff < quant_config.max_diff(), f'{max_m=}, {n=}, {k=}, {kernel_opt}, {num_groups=}, {diff:.5f}'

            # Test performance with fixed shapes
            valid_m = int(valid_mask.sum().item())
            t = bench_kineto(test_func, 'gemm_', suppress_kineto_output=True)

            sum_t += t
            max_t = max(max_t, t)
            sum_ops += 2 * valid_m * n * k
            sum_bytes += count_bytes(a, d) * valid_m / (max_m * num_groups) + count_bytes(b)

        print(f' > Perf (num_groups={num_groups:2}, expected_m_per_group={expected_m_per_group:4}, n={n:4}, k={k:4}, '
              f'{kernel_opt}, psum={1 if use_psum_layout else 0}): '
              f'{sum_t / num_tests * 1e6:4.0f} us (max: {max_t * 1e6:3.0f} us) | '
              f'{sum_ops / sum_t / 1e12:4.0f} TFLOPS | '
              f'{sum_bytes / sum_t / 1e9:4.0f} GB/s')
    print()


def test_k_grouped_gemm_contiguous() -> None:
    print('Testing k-grouped GEMM:')
    if get_arch_major() == 12:
        print(' > skip: k-grouped GEMM not yet ported to SM120')
        return

    arch_major = get_arch_major()
    test_sf_k_padding = arch_major == 10
    test_options = [(torch.float8_e4m3fn, QuantConfig(),
                     deep_gemm.k_grouped_fp8_gemm_nt_contiguous if arch_major == 9 else
                     deep_gemm.k_grouped_fp8_gemm_tn_contiguous)]
    if arch_major == 10:
        test_options.append((torch.float4_e2m1fn_x2, QuantConfig((32, 32, True, True)),
                             deep_gemm.k_grouped_fp4_gemm_nt_contiguous))
    use_ue8m0 = get_ue8m0_usage(KernelType.Kernel1D1D)
    for dtype, quant_config, gemm in test_options:
        is_fp4 = dtype == torch.float4_e2m1fn_x2
        dtype_opt = 'FP4' if is_fp4 else 'FP8'

        for num_groups, m, n, major_a, major_b, real_ks_cpu, _, _, gran_k, k_alignment, use_psum_layout, accumulate, out_dtype in \
                enumerate_k_grouped_contiguous(dtype):
            recipe = (1, 1, gran_k)

            for test_real_ks_cpu in enumerate_k_grouped_contiguous_test_variants(real_ks_cpu):
                for compact_sf in ((False, True) if use_psum_layout and not is_fp4 else (False, )):
                    total_k, a, b, c, d, ref_d, grouped_layout, host_ks_cpu = generate_k_grouped_contiguous(
                        num_groups, m, n, major_a, major_b, test_real_ks_cpu,
                        use_ue8m0=use_ue8m0, gran_k=gran_k,
                        quant_config=quant_config if is_fp4 else None,
                        use_psum_layout=use_psum_layout, k_alignment=k_alignment,
                        accumulate=accumulate, out_dtype=out_dtype, compact_sf=compact_sf)

                    initial_d = d.clone()
                    if not accumulate:
                        initial_d.fill_(float('nan'))
                    equivalent_d = initial_d.clone()
                    gemm(a, b, equivalent_d, host_ks_cpu, grouped_layout, equivalent_d if accumulate else None,
                         recipe=recipe, use_psum_layout=use_psum_layout)
                    if is_fp4 and accumulate:
                        fp8_a, fp8_b = convert_to_fp8(a), convert_to_fp8(b)
                        fp8_a = (fp8_a[0].T.contiguous(), fp8_a[1])
                        fp8_b = (fp8_b[0].T.contiguous(), fp8_b[1])
                        equivalent_fp8_d = initial_d.clone()
                        deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                            fp8_a, fp8_b, equivalent_fp8_d, host_ks_cpu, grouped_layout, equivalent_fp8_d if accumulate else None,
                            recipe=recipe, use_psum_layout=use_psum_layout)
                        mismatch_message = (f'FP4/FP8 mismatch: {m=}, {n=}, {total_k=}, '
                                            f'{test_real_ks_cpu=}, {use_psum_layout=}')
                        assert calc_diff(equivalent_d, equivalent_fp8_d) < 1e-14, mismatch_message

                    # Bitwise deterministic test
                    host_ks_options = (host_ks_cpu, None, []) if use_psum_layout else (host_ks_cpu, )
                    for test_host_ks_cpu in host_ks_options:
                        for stress_idx in range(20):
                            d.copy_(initial_d)
                            gemm(a, b, d, test_host_ks_cpu, grouped_layout, c,
                                 recipe=recipe, use_psum_layout=use_psum_layout)
                            assert_bitwise_equal(
                                d, equivalent_d,
                                f'k-grouped self-consistency at {stress_idx=}, {dtype_opt}, {m=}, {n=}, {total_k=}, '
                                f'{test_real_ks_cpu=}, {test_host_ks_cpu=}, {use_psum_layout=}, {accumulate=}, {out_dtype=}'
                            )
                        if not accumulate:
                            case_label = (f'{dtype_opt} K-grouped direct output, {m=}, {n=}, {total_k=}, '
                                          f'{test_real_ks_cpu=}, {test_host_ks_cpu=}, {use_psum_layout=}, '
                                          f'{out_dtype=}')
                            launch = lambda output, accumulator: gemm(
                                a, b, output, test_host_ks_cpu, grouped_layout, accumulator,
                                recipe=recipe, use_psum_layout=use_psum_layout)
                            assert_direct_output_matches_fp32_accumulation(d, launch, case_label)
                            if out_dtype == torch.bfloat16:
                                gemm(a, b, d, test_host_ks_cpu, grouped_layout, None,
                                     recipe=recipe, use_psum_layout=use_psum_layout,
                                     epilogue=deep_gemm.epilogue.BF16StochasticRounding())
                                assert_stochastic_bf16_matches_fp32_accumulation(d, launch, f'stochastic rounding, {case_label}')

                    if accumulate:
                        diff = calc_diff(d, ref_d)
                        assert diff < quant_config.max_diff(), (
                            f'{dtype_opt}, {m=}, {n=}, {total_k=}, {test_real_ks_cpu=}, '
                            f'{host_ks_cpu=}, {use_psum_layout=}, {accumulate=}, {out_dtype=}, {diff:.5f}')

                    # Retain legacy gran-128 prepacked SF as well as gran-32.
                    if arch_major == 10:
                        sf_ks = [ceil_div(k, gran_k) for k in
                                 (test_real_ks_cpu if compact_sf else host_ks_cpu)]
                        packed_a_groups = [
                            pack_ue8m0_to_int(torch.nn.functional.pad(
                                group_sf.T, (0, align(sf_k, 4) - sf_k)).contiguous()).T
                            for group_sf, sf_k in zip(a[1].split(sf_ks), sf_ks) if sf_k > 0
                        ]
                        ref_packed_a = torch.cat(packed_a_groups) if packed_a_groups else torch.empty(
                            (0, m), dtype=torch.int32, device=a[1].device)
                        packed_b_groups = [
                            pack_ue8m0_to_int(torch.nn.functional.pad(
                                group_sf.T, (0, align(sf_k, 4) - sf_k)).contiguous()).T
                            for group_sf, sf_k in zip(b[1].split(sf_ks), sf_ks) if sf_k > 0
                        ]
                        ref_packed_b = torch.cat(packed_b_groups) if packed_b_groups else torch.empty(
                            (0, n), dtype=torch.int32, device=b[1].device)
                        pack_kwargs = {} if compact_sf else dict(use_padded_sf_layout=True)
                        packed_layout_kwargs = {} if is_fp4 else pack_kwargs
                        for packed_host_ks_cpu in host_ks_options:
                            packed_a = (
                                a[0], deep_gemm.get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor(
                                    a[1], grouped_layout, packed_host_ks_cpu, gran_k, k_alignment, use_psum_layout,
                                    **pack_kwargs))
                            packed_b = (
                                b[0], deep_gemm.get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor(
                                    b[1], grouped_layout, packed_host_ks_cpu, gran_k, k_alignment, use_psum_layout,
                                    **pack_kwargs))
                            if compact_sf or not packed_host_ks_cpu:
                                assert torch.equal(packed_a[1][:ref_packed_a.size(0)], ref_packed_a)
                                assert torch.equal(packed_b[1][:ref_packed_b.size(0)], ref_packed_b)
                            else:
                                assert torch.equal(packed_a[1], ref_packed_a)
                                assert torch.equal(packed_b[1], ref_packed_b)

                            packed_d = initial_d.clone()
                            gemm(packed_a, packed_b, packed_d, packed_host_ks_cpu, grouped_layout, packed_d if accumulate else None,
                                 recipe=recipe, use_psum_layout=use_psum_layout, **packed_layout_kwargs)
                            if test_sf_k_padding and packed_host_ks_cpu:
                                strided_a = packed_a[0], add_sf_k_padding(packed_a[1], padding=4, k_grouped=True)
                                strided_b = packed_b[0], add_sf_k_padding(packed_b[1], padding=4, k_grouped=True)
                                strided_d = initial_d.clone()
                                gemm(strided_a, strided_b, strided_d, packed_host_ks_cpu, grouped_layout,
                                     strided_d if accumulate else None, recipe=recipe, use_psum_layout=use_psum_layout,
                                     **packed_layout_kwargs)
                                assert_bitwise_equal(strided_d, packed_d, 'K-grouped packed SF K-stride')
                                test_sf_k_padding = False
                            if accumulate:
                                packed_diff = calc_diff(packed_d, ref_d)
                                assert packed_diff < quant_config.max_diff(), (
                                    f'pre-packed INT32 SF: {dtype_opt}, {m=}, {n=}, {total_k=}, {test_real_ks_cpu=}, '
                                    f'{host_ks_cpu=}, {use_psum_layout=}, {accumulate=}, {out_dtype=}, '
                                    f'{packed_diff:.5f}')
                            else:
                                case_label = (f'pre-packed INT32 SF direct output: {dtype_opt}, {m=}, {n=}, '
                                              f'{total_k=}, {test_real_ks_cpu=}, {host_ks_cpu=}, '
                                              f'{use_psum_layout=}, {out_dtype=}')
                                assert_direct_output_matches_fp32_accumulation(
                                    packed_d,
                                    lambda output, accumulator: gemm(
                                        packed_a, packed_b, output, packed_host_ks_cpu, grouped_layout, accumulator,
                                        recipe=recipe, use_psum_layout=use_psum_layout, **packed_layout_kwargs),
                                    case_label)

            _, a, b, c, d, _, grouped_layout, host_ks_cpu = generate_k_grouped_contiguous(
                num_groups, m, n, major_a, major_b, real_ks_cpu,
                use_ue8m0=use_ue8m0, gran_k=gran_k,
                quant_config=quant_config if is_fp4 else None,
                use_psum_layout=use_psum_layout, k_alignment=k_alignment,
                accumulate=accumulate, out_dtype=out_dtype)

            # noinspection PyShadowingNames
            def test_func():
                gemm(a, b, d, host_ks_cpu, grouped_layout, c,
                     recipe=recipe, use_psum_layout=use_psum_layout)

            t = bench_kineto(test_func, 'gemm_', suppress_kineto_output=True)
            logical_k = sum(real_ks_cpu)
            out_opt = 'FP32' if out_dtype == torch.float else 'BF16'
            print(f' > Perf ({dtype_opt}, {num_groups=:2}, m={m:5}, n={n:5}, k={logical_k:5}, gran_k={gran_k:3}, '
                  f'k_alignment={k_alignment:3}, psum={int(use_psum_layout)}, acc={int(accumulate)}, {out_opt}): '
                  f'{t * 1e6:4.0f} us | '
                  f'{2 * m * n * logical_k / t / 1e12:4.0f} TFLOPS | '
                  f'{count_bytes(a, b, c, d) / 1e9 / t:4.0f} GB/s')
    print()


def _run_capturing_stdout(fn):
    sys.stdout.flush()
    with tempfile.TemporaryFile(mode="w+") as trace:
        stdout_fd = os.dup(1)
        try:
            os.dup2(trace.fileno(), 1)
            fn()
            torch.cuda.synchronize()
        finally:
            os.dup2(stdout_fd, 1)
            os.close(stdout_fd)
        trace.seek(0)
        return trace.read()


def _sm90_run(a, sa, b, sb, *, capture_config=False, **recipe):
    out = torch.empty((a.shape[0], b.shape[0]), device="cuda", dtype=torch.bfloat16)
    config_log = ""
    if capture_config:
        config_log = _run_capturing_stdout(lambda: deep_gemm.fp8_gemm_nt((a, sa), (b, sb), out, **recipe))
    else:
        deep_gemm.fp8_gemm_nt((a, sa), (b, sb), out, **recipe)
    torch.cuda.synchronize()
    return out, config_log


def _sm90_reference(a, sa, b, sb):
    # Independent FP32 dequantized reference: each K32 product has its own scales.
    n, k = b.shape
    out = torch.zeros((a.shape[0], n), device="cuda", dtype=torch.float32)
    for group in range(ceil_div(k, 32)):
        start, end = group * 32, min((group + 1) * 32, k)
        b_scale = sb[:, group].repeat_interleave(32)[:n]
        product = a[:, start:end].float() @ b[:, start:end].float().T
        out += product * sa[:, group, None] * b_scale[None, :]
    return out.to(torch.bfloat16)


def _sm90_selected_banks(config_log):
    match = re.search(r"block_m=(\d+), block_n=(\d+)", config_log)
    assert match is not None, f"SM90 did not report a selected tile: {config_log}"
    block_m, block_n = map(int, match.groups())
    # WGMMA M=64; the kernel uses a 128-row wave for larger M tiles.
    wave_m = min(block_m, 128)
    banks = 1 if block_m > wave_m else 4 if block_n <= 64 else 2
    return banks, block_m, block_n


def _check_sm90_invalid_activation_granularity():
    m = n = 32
    k = 128
    a = torch.ones((m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.ones((n, k), device="cuda").to(torch.float8_e4m3fn)
    invalid = (
        (32, 32, 32, False),
        (32, 32, 32, True),
        (128, 128, 128, False),
        (128, 128, 128, True),
        (128, 1, 128, False),
    )
    for gran_m, gran_n, gran_k, separate in invalid:
        # Allocate enough backing for every row if the guard regresses.
        backing = torch.ones((m, ceil_div(k, gran_k)), device="cuda")
        sa = backing[:ceil_div(m, gran_m)]
        sb = torch.ones((ceil_div(n, gran_n), ceil_div(k, gran_k)), device="cuda")
        recipe = (dict(recipe_a=(gran_m, gran_k), recipe_b=(gran_n, gran_k))
                  if separate else dict(recipe=(gran_m, gran_n, gran_k)))
        try:
            _sm90_run(a, sa, b, sb, **recipe)
        except RuntimeError as error:
            assert "gran_m == 1" in str(error), (recipe, str(error))
        else:
            raise AssertionError(f"SM90 accepted unsupported A-scale granularity: {recipe}")


def _check_sm90_block32_correctness():
    # Cover K128-stage fragments, M/N tails, and both physical B-scale layouts.
    # The remaining shapes select all three bank schedules on H200; fallbacks
    # keep this check useful when another Hopper selects different tiles.
    cases = (
        (1, 8, 32, False, False, False),
        (17, 40, 96, True, True, False),
        (65, 72, 160, False, True, False),
        (129, 96, 224, True, False, False),
        (128, 32, 2048, False, False, True),
        (2048, 1024, 512, True, True, True),
        (2048, 2048, 512, False, False, True),
        (2048, 1024, 2048, True, True, True),
        (4096, 2048, 512, False, False, True),
    )
    observed_banks = set()
    for m, n, k, transpose_sb, separate_recipe, check_banks in cases:
        a = torch.randint(0, 4, (m, k), device="cuda").float().to(torch.float8_e4m3fn)
        b = torch.randint(0, 4, (n, k), device="cuda").float().to(torch.float8_e4m3fn)
        sa = torch.pow(2.0, torch.randint(-3, 1, (m, ceil_div(k, 32)), device="cuda").float())
        sb = torch.pow(2.0, torch.randint(-3, 1, (ceil_div(n, 32), ceil_div(k, 32)), device="cuda").float())
        if transpose_sb:
            sb = sb.T.contiguous().T
        recipe = (dict(recipe_a=(1, 32), recipe_b=(32, 32))
                  if separate_recipe else dict(recipe=(1, 32, 32)))
        actual, config_log = _sm90_run(a, sa, b, sb, capture_config=check_banks, **recipe)
        expected = _sm90_reference(a, sa, b, sb)
        assert torch.equal(actual, expected), (
            f"block32 mismatch at {m=}, {n=}, {k=}, {transpose_sb=}, {separate_recipe=}; "
            f"max error={(actual.float() - expected.float()).abs().max().item()}")
        bank_note = ""
        if check_banks:
            banks, block_m, block_n = _sm90_selected_banks(config_log)
            observed_banks.add(banks)
            bank_note = f" banks={banks} tile=({block_m},{block_n})"
        print(f"PASS block32 M={m} N={n} K={k} transposed_B_scales={transpose_sb}{bank_note}", flush=True)
        if observed_banks == {1, 2, 4}:
            break
    assert observed_banks == {1, 2, 4}, observed_banks


def test_sm90_block32() -> None:
    if get_arch_major() != 9:
        return
    previous_print_configs = os.environ.get("DG_PRINT_CONFIGS")
    os.environ["DG_PRINT_CONFIGS"] = "1"
    try:
        torch.manual_seed(32)
        _check_sm90_invalid_activation_granularity()
        _check_sm90_block32_correctness()
    finally:
        if previous_print_configs is None:
            os.environ.pop("DG_PRINT_CONFIGS", None)
        else:
            os.environ["DG_PRINT_CONFIGS"] = previous_print_configs


def _sm90_selected_tile(config_log):
    match = re.search(r"block_m=(\d+), block_n=(\d+)", config_log)
    assert match is not None, f"SM90 did not report a selected tile: {config_log}"
    return tuple(map(int, match.groups()))


def _check_sm90_dense_k_block_tails():
    # 33 K blocks wrap the 16-stage ring twice
    covered = set()
    for block_n in (16, 48, 96, 128, 144, 192):
        deep_gemm.set_block_size_multiple_of((1, block_n))
        for m in (1, 33, 64):
            for num_k_blocks in (1, 2, 3, 9, 33):
                n, k = 2 * block_n + 16, num_k_blocks * 128
                a = torch.randint(0, 4, (m, k), device="cuda").float().to(torch.float8_e4m3fn)
                b = torch.randint(0, 4, (n, k), device="cuda").float().to(torch.float8_e4m3fn)
                sa = torch.pow(2.0, torch.randint(-3, 1, (m, num_k_blocks), device="cuda").float())
                sb = torch.pow(2.0, torch.randint(-3, 1, (ceil_div(n, 128), num_k_blocks), device="cuda").float())
                actual, config_log = _sm90_run(a, sa, b, sb, capture_config=True, recipe=(1, 128, 128))
                expected = _sm90_reference(a, sa.repeat_interleave(4, dim=1), b,
                                           sb.repeat_interleave(4, dim=0).repeat_interleave(4, dim=1))
                assert torch.equal(actual, expected), (
                    f"1D2D mismatch at {m=}, {n=}, {k=}, {block_n=}; "
                    f"max error={(actual.float() - expected.float()).abs().max().item()}")
                selected_m, selected_n = _sm90_selected_tile(config_log)
                if selected_m <= 64 and selected_n <= 128:
                    covered.add(num_k_blocks % 2)
    deep_gemm.set_block_size_multiple_of(1)
    assert covered == {0, 1}, covered


def _check_sm90_masked_k_block_tails():
    # Masked grouped GEMMs with small expected M select 64-row tiles, which take the two-bank loop too
    num_groups, max_m, n = 4, 128, 272
    masked_m = torch.tensor([1, 37, 128, 64], device="cuda", dtype=torch.int)
    for num_k_blocks in (3, 4):
        k = num_k_blocks * 128
        a = torch.randint(0, 4, (num_groups, max_m, k), device="cuda").float().to(torch.float8_e4m3fn)
        b = torch.randint(0, 4, (num_groups, n, k), device="cuda").float().to(torch.float8_e4m3fn)
        sa = torch.pow(2.0, torch.randint(-3, 1, (num_groups, max_m, num_k_blocks), device="cuda").float())
        sb = torch.pow(2.0, torch.randint(-3, 1, (num_groups, ceil_div(n, 128), num_k_blocks), device="cuda").float())
        for j in range(num_groups):
            sa[j, masked_m[j].item():] = 0
        d = torch.empty((num_groups, max_m, n), device="cuda", dtype=torch.bfloat16)
        config_log = _run_capturing_stdout(lambda: deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked(
            (a, sa), (b, sb), d, masked_m, 48, recipe=(1, 128, 128), disable_ue8m0_cast=True))
        assert _sm90_selected_tile(config_log)[0] == 64, config_log
        for j in range(num_groups):
            rows = masked_m[j].item()
            expected = _sm90_reference(a[j, :rows], sa[j, :rows].repeat_interleave(4, dim=1), b[j],
                                       sb[j].repeat_interleave(4, dim=0).repeat_interleave(4, dim=1))
            assert torch.equal(d[j, :rows], expected), f"masked 1D2D mismatch at group {j}, {rows=}, {k=}"


def test_sm90_k_block_tails() -> None:
    # Single warp-group 1D2D tiles alternate two accumulator banks across K blocks and leave the loop on
    # either bank, so cover odd and even K block counts, N tails and two B-scale rows against an exact reference
    if get_arch_major() != 9:
        return
    torch.manual_seed(128)
    previous_print_configs = os.environ.get("DG_PRINT_CONFIGS")
    os.environ["DG_PRINT_CONFIGS"] = "1"
    try:
        _check_sm90_dense_k_block_tails()
        _check_sm90_masked_k_block_tails()
    finally:
        deep_gemm.set_block_size_multiple_of(1)
        if previous_print_configs is None:
            os.environ.pop("DG_PRINT_CONFIGS", None)
        else:
            os.environ["DG_PRINT_CONFIGS"] = previous_print_configs
    print('PASS SM90 1D2D K block tails')


def test_sm120_split_k_sf_alignment() -> None:
    # With few MN blocks SM120 splits K. Without a scale-tile check after the caps, the K-block cap left 10, 9 and 9
    # K blocks per partition at K 2560, 3584 and 4608, across the 4-block packed scale tile, and the output was wrong
    if get_arch_major() != 12:
        return
    torch.manual_seed(475)
    quant_config = QuantConfig()
    kernel_type = KernelType.Kernel1D1D
    use_ue8m0 = get_ue8m0_usage(kernel_type)
    for m, n in ((32, 64), (1, 512), (64, 2560)):
        for k in (2560, 3584, 4608, 5632):
            a, b, _, d, ref_d = generate_normal(m, n, k, MajorTypeAB.KMajor, MajorTypeAB.KMajor, False,
                                                torch.bfloat16, kernel_type, use_ue8m0=use_ue8m0,
                                                quant_config=quant_config)
            deep_gemm.fp8_fp4_gemm_nt(a, b, d, disable_ue8m0_cast=not use_ue8m0)
            diff = calc_diff(d, ref_d)
            assert diff < quant_config.max_diff(), f'{m=}, {n=}, {k=}, {diff=:.5f}'
    print('PASS SM120 split-K scale alignment')


if __name__ == '__main__':
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    for name in sys.argv[1:] or ['test_gemm', 'test_m_grouped_gemm_contiguous', 'test_m_grouped_gemm_masked',
                                 'test_k_grouped_gemm_contiguous', 'test_sm90_block32', 'test_sm90_k_block_tails',
                                 'test_sm120_split_k_sf_alignment']:
        globals()[name]()
