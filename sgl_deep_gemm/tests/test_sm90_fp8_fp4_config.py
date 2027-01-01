"""Exercise SM90 host configuration boundaries without allocating model weights."""

import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

from torch.utils.cpp_extension import CUDA_HOME


_PROBE_SOURCE = r'''
#include <bit>
#include <iostream>
#include <csrc/jit_kernels/heuristics/sm90.hpp>
#include <csrc/jit_kernels/heuristics/sm90_fp8_fp4_mega_moe.hpp>

using namespace deep_gemm;

static MegaMoESM90FP8FP4Config make_config(int capacity, int experts_per_rank,
                                        int intermediate, int tokens, bool split_k) {
    constexpr int ranks = 4, hidden = 4096, topk = 8, gran_k = 128;
    const int experts = ranks * experts_per_rank;
    const auto [ring, lag] = get_num_ring_tokens_for_sm90_fp8_fp4_mega_moe(
        ranks, experts, experts_per_rank, capacity, topk, hidden, intermediate, 0, gran_k);
    const int pool = ring == 0 ? get_num_max_pool_tokens_sm90_fp8_fp4(
        ranks, capacity, topk, experts_per_rank) : ring;
    return get_mega_moe_config_sm90_fp8_fp4(
        ranks, experts, experts_per_rank, capacity, tokens, topk, hidden, intermediate,
        get_num_padded_sf_pool_tokens_sm90_fp8_fp4(pool), gran_k,
        ring, tokens, lag, true, true, split_k);
}

static unsigned tag_bits(int experts, int pool_blocks, int intermediate, int block_n) {
    // Independent encoding-width reference, including a bit for exact powers of two.
    return std::bit_width(static_cast<unsigned>(experts)) +
           std::bit_width(static_cast<unsigned>(pool_blocks)) +
           std::bit_width(static_cast<unsigned>(std::max(2 * intermediate, 4096) / block_n));
}

static void check_boundaries() {
    // No device query or CUDA allocation is needed by the host selector.
    runtime->num_sms = 132;
    const auto split = make_config(32768, 128, 2048, 1, true);
    DG_HOST_ASSERT(tag_bits(128, split.num_max_pool_tokens / split.block_m, 2048, split.block_n) == 28);
    DG_HOST_ASSERT(split.split_k_max_tokens > 0);
    DG_HOST_ASSERT(make_config(32768, 128, 2048, 1, false).split_k_max_tokens == 0);

    const auto fallback = make_config(65536, 128, 2048, 1, true);
    const auto ordinary = make_config(65536, 128, 2048, 1, false);
    DG_HOST_ASSERT(fallback.num_max_pool_tokens == 2113408);
    DG_HOST_ASSERT(tag_bits(128, fallback.num_max_pool_tokens / fallback.block_m, 2048, fallback.block_n) == 29);
    DG_HOST_ASSERT(fallback.num_ring_tokens < fallback.num_max_pool_tokens);
    DG_HOST_ASSERT(tag_bits(128, fallback.num_ring_tokens / fallback.block_m, 2048, fallback.block_n) < 29);
    DG_HOST_ASSERT(fallback.split_k_max_tokens == 0 and ordinary.split_k_max_tokens == 0);
    DG_HOST_ASSERT(fallback.block_m == ordinary.block_m and fallback.block_n == ordinary.block_n and
                   fallback.num_stages == ordinary.num_stages and fallback.smem_size == ordinary.smem_size);

    bool rejected = false;
    try {
        static_cast<void>(make_config(32768, 512, 1024, 64, false));
    } catch (const DGException& error) {
        rejected = std::string(error.what()).find("tile-tag bits") != std::string::npos;
        if (not rejected)
            throw;
    }
    DG_HOST_ASSERT(rejected);

    // Check the actual schedule, including an idle rank with the same collective bound.
    const auto nvfp4 = [](int hidden, int intermediate, int topk, int bound, bool split_n,
                         int capacity = 128, int local_experts = 4) {
        constexpr int ranks = 4;
        const int experts = ranks * local_experts;
        const auto [ring, lag] = get_num_ring_tokens_for_sm90_fp8_fp4_mega_moe(
            ranks, experts, local_experts, capacity, topk, hidden, intermediate, 0, 128);
        const int pool = ring ? ring : get_num_max_pool_tokens_sm90_fp8_fp4(ranks, capacity, topk, local_experts);
        return get_mega_moe_config_sm90_fp8_fp4(
            ranks, experts, local_experts, capacity, 0, topk, hidden, intermediate,
            get_num_padded_sf_pool_tokens_sm90_fp8_fp4(pool), 128, ring, bound, lag,
            true, true, false, false, true, false, split_n).block_m;
    };
    DG_HOST_ASSERT(nvfp4(1024, 512, 2, 64, true) == 64);
    DG_HOST_ASSERT(nvfp4(1024, 512, 2, 64, false) == 128);
    DG_HOST_ASSERT(nvfp4(1024, 512, 2, 65, true) == 128);
    DG_HOST_ASSERT(nvfp4(512, 512, 4, 64, true) == 128);  // Four slices exceed the row.
    DG_HOST_ASSERT(nvfp4(2048, 4096, 8, 32, true, 32768, 256) == 128);  // 30 vs 29 tag bits.
    runtime->num_sms = 8;
    DG_HOST_ASSERT(nvfp4(6144, 3072, 4, 64, true, 6144, 32) == 128);  // Only one split-N stage fits.

    // Keep the GPU output-contract fixture on the oversized-worklist fallback.
    runtime->num_sms = 78;
    const auto [ring, lag] = get_num_ring_tokens_for_sm90_fp8_fp4_mega_moe(
        1, 8, 8, 20480, 6, 4096, 2048, 0, 128);
    const auto fp8 = get_mega_moe_config_sm90_fp8_fp4(
        1, 8, 8, 20480, 4, 6, 4096, 2048,
        get_num_padded_sf_pool_tokens_sm90_fp8_fp4(ring), 128, ring, 0, lag);
    DG_HOST_ASSERT(fp8.block_m == 64 and fp8.block_n == 256 and
                   fp8.num_epilogue_threads == 256 and fp8.num_stages == 4);
    DG_HOST_ASSERT(layout::get_sm90_fp8_fp4_moe_combine_worklist_bytes(20480, 78, 8) >
                   fp8.num_stages * align(fp8.block_m * static_cast<int>(sizeof(float)), 128));
    std::cout << "SM90_CONFIG_BOUNDARIES_PASS\n";
}

extern "C" int run_config_boundaries() {
    try {
        check_boundaries();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
'''


@unittest.skipUnless(sys.platform.startswith('linux'), 'requires Linux CUDA build dependencies')
class TestSM90FP8FP4Config(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if CUDA_HOME is None or shutil.which(os.environ.get('CXX', 'c++')) is None:
            raise unittest.SkipTest('requires a CUDA toolkit and C++ compiler')
        repo = Path(__file__).resolve().parents[2]
        directory = tempfile.TemporaryDirectory(prefix='deep-gemm-sm90-config-')
        cls.addClassCleanup(directory.cleanup)
        source = Path(directory.name) / 'probe.cpp'
        source.write_text(_PROBE_SOURCE)
        cls.probe = Path(directory.name) / 'probe.so'
        build = runpy.run_path(str(repo / 'sgl_deep_gemm' / 'build_ext.py'))
        command = build['get_compile_command'](str(repo), str(cls.probe), CUDA_HOME)
        command[command.index(str(repo / 'csrc' / 'torch_library_api.cpp'))] = str(source)
        command.extend(['-DDG_USE_TORCH_LIBRARY=1', '-DDJ_DISABLE_GIL=1', f'-I{repo}'])
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise RuntimeError(result.stdout + result.stderr)

    def test_tile_tag_boundaries(self):
        env = os.environ.copy()
        env['DG_USE_PYTORCH_CUBLASLT_HANDLE'] = '1'
        # The probe uses libtorch's host runtime only, without a device or model allocation.
        env['CUDA_VISIBLE_DEVICES'] = ''
        child = '''\
import ctypes
import sys
import torch
probe = ctypes.CDLL(sys.argv[1])
probe.run_config_boundaries.restype = ctypes.c_int
raise SystemExit(probe.run_config_boundaries())
'''
        result = subprocess.run([sys.executable, '-c', child, str(self.probe)],
                                env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('SM90_CONFIG_BOUNDARIES_PASS', result.stdout)


if __name__ == '__main__':
    unittest.main()
