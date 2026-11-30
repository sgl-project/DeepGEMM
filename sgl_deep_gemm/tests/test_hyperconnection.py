import os
import torch
import random
import re
import shutil
import tempfile
from pathlib import Path

import deep_gemm
from deep_gemm.testing import (
    test_filter,
    bench_kineto,
    calc_diff, count_bytes
)
from deep_gemm.utils import align
from generators import get_arch_major


@test_filter(lambda: get_arch_major() >= 9)
def test_hc_prenorm_gemm() -> None:
    # Needs TF32 precision for PyTorch GEMMs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print('Testing hyperconnection prenorm GEMM:')
    for m in (13, 137, 4096, 8192):
        for n, k in [(24, 28672), (24, 7680), (24, 7168)]:
            for num_splits in [None, 16]:
                a = torch.randn((m, k), dtype=torch.bfloat16, device='cuda')
                b = torch.randn((n, k), dtype=torch.float, device='cuda')
                d = torch.empty((m, n), dtype=torch.float, device='cuda') if num_splits is None else \
                        torch.empty((num_splits, m, n), dtype=torch.float, device='cuda')
                s = torch.empty((m, ), dtype=torch.float, device='cuda') if num_splits is None else \
                        torch.empty((num_splits, m), dtype=torch.float, device='cuda')
                deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s, num_splits=num_splits)
                final_d = d if num_splits is None else d.sum(0)
                final_s = s if num_splits is None else s.sum(0)

                ref_d = a.float() @ b.T
                ref_s = a.float().square().sum(-1)

                diff = max(calc_diff(final_d, ref_d), calc_diff(final_s, ref_s))
                assert diff < 1e-8, f'{m=}, {n=}, {k=}, {diff:.10f}'

                t = bench_kineto(lambda: deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s, num_splits=num_splits), 'tf32_hc_prenorm_gemm', suppress_kineto_output=True)
                print(f' > Perf (m={m:5}, n={n:5}, k={k:5}, num_splits={(num_splits or 0):2}): '
                      f'{t * 1e6:4.0f} us | '
                      f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
                      f'{count_bytes(a, b, d, s) / 1e9 / t:4.0f} GB/s')
    print()




def _check_hc_prenorm_gemm_concurrent_streams() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cases = []
    for m in (13, 137):
        for num_splits in (None, 16):
            n, k = 24, 7168
            a = torch.randn((m, k), dtype=torch.bfloat16, device='cuda')
            b = torch.randn((n, k), dtype=torch.float, device='cuda')
            d_shape = (m, n) if num_splits is None else (num_splits, m, n)
            s_shape = (m,) if num_splits is None else (num_splits, m)
            d = torch.empty(d_shape, dtype=torch.float, device='cuda')
            s = torch.empty(s_shape, dtype=torch.float, device='cuda')
            # Compile each specialization before queueing concurrent work.
            deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s, num_splits=num_splits)
            ref_d = a.float() @ b.T
            ref_s = a.float().square().sum(-1)
            cases.append((a, b, num_splits, d_shape, s_shape, ref_d, ref_s))

    streams = [torch.cuda.Stream() for _ in cases]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())

    outputs = []
    for _ in range(8):
        for stream, (a, b, num_splits, d_shape, s_shape, ref_d, ref_s) in zip(streams, cases):
            with torch.cuda.stream(stream):
                d = torch.empty(d_shape, dtype=torch.float, device='cuda')
                s = torch.empty(s_shape, dtype=torch.float, device='cuda')
                deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s, num_splits=num_splits)
                outputs.append((d, s, num_splits, ref_d, ref_s))
    torch.cuda.synchronize()

    for d, s, num_splits, ref_d, ref_s in outputs:
        final_d = d if num_splits is None else d.sum(0)
        final_s = s if num_splits is None else s.sum(0)
        diff = max(calc_diff(final_d, ref_d), calc_diff(final_s, ref_s))
        assert diff < 1e-8, f'{num_splits=}, {diff:.10f}'
    print('Concurrent HC-prenorm GEMM passed')


@test_filter(lambda: get_arch_major() == 10)
def test_hc_prenorm_gemm_dual() -> None:
    print('Testing dual hyperconnection prenorm GEMM:')
    n, k = 24, 20480
    for m in (13, 137, 512, 1024, 4096):
        for num_splits in (None, 8, 16):
            a = torch.randn((m, k), dtype=torch.bfloat16, device='cuda')
            w = torch.randn((n, k), dtype=torch.float, device='cuda') * 0.02
            b = w.bfloat16().float()
            b2 = (w - b).contiguous()

            def empty():
                d_shape = (m, n) if num_splits is None else (num_splits, m, n)
                s_shape = (m, ) if num_splits is None else (num_splits, m)
                return torch.empty(d_shape, dtype=torch.float, device='cuda'), \
                    torch.empty(s_shape, dtype=torch.float, device='cuda')

            d, s = empty()
            d2, s2 = empty()
            deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s, num_splits=num_splits)
            deep_gemm.tf32_hc_prenorm_gemm(a, b2, d2, s2, num_splits=num_splits)
            dual_d, dual_s = empty()
            dual_d2, _ = empty()
            deep_gemm.tf32_hc_prenorm_gemm_dual(a, b, b2, dual_d, dual_d2, dual_s, num_splits=num_splits)
            assert torch.equal(dual_d, d) and torch.equal(dual_d2, d2) and torch.equal(dual_s, s), f'{m=}, {num_splits=}'

            os.environ['DG_HC_PRENORM_BLOCK_M'] = '64'
            try:
                bm64_d, bm64_s = empty()
                bm64_d2, _ = empty()
                deep_gemm.tf32_hc_prenorm_gemm_dual(a, b, b2, bm64_d, bm64_d2, bm64_s, num_splits=num_splits)
            finally:
                del os.environ['DG_HC_PRENORM_BLOCK_M']
            assert torch.equal(bm64_d, d) and torch.equal(bm64_d2, d2) and torch.equal(bm64_s, s), f'{m=}, {num_splits=}'

            t = bench_kineto(lambda: deep_gemm.tf32_hc_prenorm_gemm_dual(a, b, b2, dual_d, dual_d2, dual_s, num_splits=num_splits),
                             'tf32_hc_prenorm_gemm', suppress_kineto_output=True)
            print(f' > Perf (m={m:5}, n={n:5}, k={k:5}, num_splits={(num_splits or 0):2}): {t * 1e6:4.0f} us')
    print()


@test_filter(lambda: get_arch_major() == 10)
def test_hc_prenorm_gemm_nonzero_tmem_base() -> None:
    library_root = Path(deep_gemm.__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
        include = Path(directory) / 'include'
        shutil.copytree(library_root / 'include', include, symlinks=True)
        header = include / 'deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh'
        source = header.read_text()
        allocation = '        ptx::Allocator1Sm().allocate(kNumTmemCols, tmem_ptr_in_smem);\n'
        assert source.count(allocation) == 1
        source = source.replace(allocation,
            '        ptx::Allocator1Sm().allocate(256, &reserved_tmem_base);\n' +
            allocation + '        ptx::Allocator1Sm().release_allocation_lock();\n')
        # Reserve half the TMEM in the same CTA so the kernel must use a nonzero base.
        initialization = '    // Initialize barriers\n'
        assert source.count(initialization) == 1
        source = source.replace(initialization,
            '    DG_STATIC_ASSERT(kNumTmemCols == 256, "Test requires 256 kernel columns");\n'
            '    __shared__ uint32_t reserved_tmem_base;\n\n' + initialization)
        synchronization = source.index('    __syncthreads();\n', source.index(allocation))
        synchronization += len('    __syncthreads();\n')
        source = (source[:synchronization] +
                  '    DG_DEVICE_ASSERT(*tmem_ptr_in_smem != 0);\n' + source[synchronization:])
        # Free the fixture first, leaving the kernel's original deallocation untouched.
        source, count = re.subn(
            r'        if \(warp_idx == 1\)\n(            ptx::Allocator1Sm\(\).free\([^\n]+\);)\n',
            r'        if (warp_idx == 1) {\n'
            r'            ptx::Allocator1Sm().free(reserved_tmem_base, 256);\n\1\n        }\n',
            source)
        assert count == 1
        header.write_text(source)
        torch.cuda.synchronize()
        deep_gemm._C.init(directory, '')
        try:
            _check_hc_prenorm_gemm_concurrent_streams()
        finally:
            deep_gemm._C.init(str(library_root), '')


def _radix4_reduce(partials: torch.Tensor) -> torch.Tensor:
    cur = partials
    while cur.shape[0] > 1:
        n = cur.shape[0]
        groups = []
        for g in range(0, n, 4):
            acc = torch.zeros_like(cur[0])
            for i in range(4):
                acc = acc + cur[g + i]
            groups.append(acc)
        cur = torch.stack(groups, dim=0)
    return cur[0]


def _hc_prenorm_num_leaves(k: int) -> int:
    num_blocks = k // 64
    for cand in (64, 16, 4, 1):
        if num_blocks % cand == 0:
            return cand
    return 1


@test_filter(lambda: get_arch_major() == 10)
def test_bf16x2_hc_prenorm_gemm() -> None:
    print('Testing batch-invariant BF16x2 hyperconnection prenorm GEMM:')
    # Empty M is a no-op.
    empty_a = torch.empty((0, 16384), dtype=torch.bfloat16, device='cuda')
    empty_b = torch.empty((24, 16384), dtype=torch.float, device='cuda')
    empty_d = torch.empty((0, 24), dtype=torch.float, device='cuda')
    empty_s = torch.empty((0,), dtype=torch.float, device='cuda')
    deep_gemm.bf16x2_hc_prenorm_gemm(empty_a, empty_b, empty_d, empty_s)

    for n, k in [(24, 28672), (24, 20480), (24, 16384), (24, 14336), (16, 7680), (32, 7168), (8, 128), (24, 64)]:
        num_leaves = _hc_prenorm_num_leaves(k)
        splits = [s for s in (1, 4, 16, 64) if s <= num_leaves]
        b = (torch.randn((n, k), dtype=torch.float, device='cuda') * 0.02).contiguous()

        for m in (13, 137, 4096):
            a = torch.randn((m, k), dtype=torch.bfloat16, device='cuda')
            d_ref = torch.empty((m, n), dtype=torch.float, device='cuda')
            s_ref = torch.empty((m,), dtype=torch.float, device='cuda')
            deep_gemm.bf16x2_hc_prenorm_gemm(a, b, d_ref, s_ref)

            fp64_d = (a.double() @ b.double().T).float()
            fp64_s = a.double().square().sum(-1).float()
            diff_d = calc_diff(d_ref, fp64_d)
            diff_s = calc_diff(s_ref, fp64_s)
            assert diff_d < 1e-8 and diff_s < 1e-11, f'{m=}, {n=}, {k=}, {diff_d=:.3e}, {diff_s=:.3e}'

            for num_splits in splits:
                d = torch.empty((num_splits, m, n), dtype=torch.float, device='cuda')
                s = torch.empty((num_splits, m), dtype=torch.float, device='cuda')
                deep_gemm.bf16x2_hc_prenorm_gemm(a, b, d, s, num_splits=num_splits)
                red_d = _radix4_reduce(d)
                red_s = _radix4_reduce(s)
                assert torch.equal(red_d, d_ref), f'split d mismatch: {m=}, {n=}, {k=}, {num_splits=}'
                assert torch.equal(red_s, s_ref), f'split s mismatch: {m=}, {n=}, {k=}, {num_splits=}'

        # Bitwise invariance across padded M buckets, trailing rows, and BLOCK_M in {64, 128}.
        real = 26
        a_real = torch.randn((real, k), dtype=torch.bfloat16, device='cuda')
        d_real = torch.empty((real, n), dtype=torch.float, device='cuda')
        s_real = torch.empty((real,), dtype=torch.float, device='cuda')
        deep_gemm.bf16x2_hc_prenorm_gemm(a_real, b, d_real, s_real)

        for padded, num_splits, block_m in [
            (64, min(64, num_leaves), '64'),
            (384, min(16, num_leaves), '128'),
            (416, min(16, num_leaves), '64'),
            (1024, min(4, num_leaves), '128'),
            (4096, 1, '128'),
        ]:
            os.environ['DG_HC_PRENORM_BLOCK_M'] = block_m
            try:
                for random_tail in (False, True):
                    a_pad = torch.randn((padded, k), dtype=torch.bfloat16, device='cuda') if random_tail else \
                        torch.zeros((padded, k), dtype=torch.bfloat16, device='cuda')
                    a_pad[:real] = a_real
                    d_pad = torch.empty((num_splits, padded, n), dtype=torch.float, device='cuda')
                    s_pad = torch.empty((num_splits, padded), dtype=torch.float, device='cuda')
                    deep_gemm.bf16x2_hc_prenorm_gemm(a_pad, b, d_pad, s_pad, num_splits=num_splits)
                    assert torch.equal(_radix4_reduce(d_pad)[:real], d_real), (
                        f'pad d mismatch: {n=}, {k=}, {padded=}, {num_splits=}, {block_m=}, {random_tail=}'
                    )
                    assert torch.equal(_radix4_reduce(s_pad)[:real], s_real), (
                        f'pad s mismatch: {n=}, {k=}, {padded=}, {num_splits=}, {block_m=}, {random_tail=}'
                    )
            finally:
                del os.environ['DG_HC_PRENORM_BLOCK_M']

        if n == 24 and k in (16384, 28672):
            for m, num_splits in [(1, 64), (64, 64), (384, 16), (4096, 4), (8192, 1)]:
                a = torch.randn((m, k), dtype=torch.bfloat16, device='cuda')
                d = torch.empty((num_splits, m, n), dtype=torch.float, device='cuda')
                s = torch.empty((num_splits, m), dtype=torch.float, device='cuda')
                t = bench_kineto(
                    lambda: deep_gemm.bf16x2_hc_prenorm_gemm(a, b, d, s, num_splits=num_splits),
                    'bf16x2_hc_prenorm_gemm',
                    suppress_kineto_output=True,
                )
                print(f' > Perf (m={m:5}, n={n:2}, k={k:5}, num_splits={num_splits:2}): '
                      f'{t * 1e6:5.1f} us | '
                      f'{count_bytes(a, b, d, s) / 1e9 / t:4.0f} GB/s')
    print()


@test_filter(lambda: get_arch_major() == 10)
def test_bf16x2_hc_prenorm_gemm_nonzero_tmem_base() -> None:
    library_root = Path(deep_gemm.__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
        include = Path(directory) / 'include'
        shutil.copytree(library_root / 'include', include, symlinks=True)
        header = include / 'deep_gemm/impls/sm100_bf16x2_hc_prenorm_gemm.cuh'
        source = header.read_text()
        allocation = '        ptx::Allocator1Sm().allocate(kNumTmemCols, tmem_ptr_in_smem);\n'
        assert source.count(allocation) == 1
        source = source.replace(
            allocation,
            '        ptx::Allocator1Sm().allocate(128, &reserved_tmem_base);\n' +
            allocation +
            '        ptx::Allocator1Sm().release_allocation_lock();\n',
        )
        tmem_decl = '    const auto warp_idx = cutlass::canonical_warp_idx_sync();\n'
        assert source.count(tmem_decl) == 1
        source = source.replace(tmem_decl, '    __shared__ uint32_t reserved_tmem_base;\n' + tmem_decl)
        sync_marker = '    __syncthreads();\n    const uint32_t tmem_base = *tmem_ptr_in_smem;\n'
        assert source.count(sync_marker) == 1
        source = source.replace(sync_marker, sync_marker + '    DG_DEVICE_ASSERT(tmem_base != 0);\n')
        free_1 = '            if (warp_idx == 1)\n                ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);\n'
        free_2 = '            ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);\n'
        assert source.count(free_1) == 1 and source.count(free_2) == 2
        source = source.replace(
            free_1,
            '            if (warp_idx == 1) {\n'
            '                ptx::Allocator1Sm().free(reserved_tmem_base, 128);\n'
            '                ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);\n'
            '            }\n',
            1,
        )
        source = source.replace(
            '        if (warp_idx == 2) {\n'
            '            ptx::tcgen05_after_thread_sync();\n'
            '            ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);\n'
            '        }\n',
            '        if (warp_idx == 2) {\n'
            '            ptx::tcgen05_after_thread_sync();\n'
            '            ptx::Allocator1Sm().free(reserved_tmem_base, 128);\n'
            '            ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);\n'
            '        }\n',
            1,
        )
        header.write_text(source)
        torch.cuda.synchronize()
        deep_gemm._C.init(directory, '')
        try:
            n, k = 24, 7168
            b = (torch.randn((n, k), dtype=torch.float, device='cuda') * 0.02).contiguous()
            for m in (13, 137):
                a = torch.randn((m, k), dtype=torch.bfloat16, device='cuda')
                # Covers both 384-thread (num_splits=1, kR4Levels=2) and 256-thread (num_splits=16, kR4Levels=0).
                d1 = torch.empty((m, n), dtype=torch.float, device='cuda')
                s1 = torch.empty((m,), dtype=torch.float, device='cuda')
                deep_gemm.bf16x2_hc_prenorm_gemm(a, b, d1, s1)
                d16 = torch.empty((16, m, n), dtype=torch.float, device='cuda')
                s16 = torch.empty((16, m), dtype=torch.float, device='cuda')
                deep_gemm.bf16x2_hc_prenorm_gemm(a, b, d16, s16, num_splits=16)
                assert torch.equal(_radix4_reduce(d16), d1)
                assert torch.equal(_radix4_reduce(s16), s1)
                fp64_d = (a.double() @ b.double().T).float()
                assert calc_diff(d1, fp64_d) < 1e-8
            print('Nonzero TMEM base BF16x2 HC-prenorm GEMM passed')
        finally:
            deep_gemm._C.init(str(library_root), '')


if __name__ == '__main__':
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    test_hc_prenorm_gemm()
    test_hc_prenorm_gemm_dual()
    test_hc_prenorm_gemm_nonzero_tmem_base()
    test_bf16x2_hc_prenorm_gemm()
    test_bf16x2_hc_prenorm_gemm_nonzero_tmem_base()
