"""Exercise SM10x MegaMoE host legality and performance policy without a GPU."""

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
#include <cstdlib>
#include <iostream>
#include <csrc/jit_kernels/heuristics/mega_moe.hpp>

using namespace deep_gemm;

static int align_ring(int num_ranks, int num_experts, int max_tokens, int topk,
                      const SM10xArch& arch, const MmaKind& mma_kind, int cap_override = 0) {
    const int epr = num_experts / num_ranks;
    int ring = cap_override > 0 ? cap_override :
        layout::get_num_max_pool_tokens(num_ranks, max_tokens, topk, epr);
    const int lcm = can_use_block_m_256(arch, mma_kind) ?
        layout::kLCMCandidateBlockMWith256 : layout::kLCMCandidateBlockM;
    return math::align(ring, lcm);
}

static MegaMoEConfigParams make_params(
    int num_ranks, int num_experts, int max_tokens, int num_tokens, int topk,
    int hidden, int inter, MmaKind mma_kind, bool fp4_weights = true,
    int gran_k = 32, bool has_shared = false, bool is_gated = true,
    bool use_fp8_combine = false, bool with_post_expert_norm = false,
    bool allow_in_kernel_combine = true, bool native_weight_layout = true,
    int ring_tokens = 0, std::optional<int64_t> global_num_tokens = std::nullopt,
    SM10xArch arch = SM10xArch::SM107) {
    const bool reaches_256 = can_use_block_m_256(arch, mma_kind);
    const int ring = ring_tokens > 0 ? ring_tokens :
        align_ring(num_ranks, num_experts, max_tokens, topk, arch, mma_kind);
    int sf_ring = 0;
    if (is_mma_with_sf(mma_kind)) {
        for (const int& candidate : layout::kCandidateBlockM) {
            if (candidate == 256 and not reaches_256)
                continue;
            sf_ring = std::max(sf_ring, layout::get_num_sf_ring_tokens(ring, candidate));
        }
    }
    return {
        .num_ranks = num_ranks,
        .num_experts = num_experts,
        .num_experts_per_rank = num_experts / num_ranks,
        .num_max_tokens_per_rank = max_tokens,
        .num_tokens = num_tokens,
        .num_topk = topk,
        .hidden = hidden,
        .intermediate_hidden = inter,
        .num_ring_tokens = ring,
        .num_sf_ring_tokens = sf_ring,
        .mma_kind = mma_kind,
        .global_num_tokens = global_num_tokens,
        .fp4_weights = fp4_weights,
        .gran_k = gran_k,
        .has_shared = has_shared,
        .is_gated = is_gated,
        .use_fp8_combine = use_fp8_combine,
        .with_post_expert_norm = with_post_expert_norm,
        .allow_in_kernel_combine = allow_in_kernel_combine,
        .native_weight_layout = native_weight_layout,
    };
}

static void check_collective_invariance() {
    MegaMoEEnvOverrides atomic_env{};
    atomic_env.enable_in_kernel_combine = true;
    for (const auto& arch : {SM10xArch::SM100, SM10xArch::SM103, SM10xArch::SM107}) {
        // Mixed-batch peers: rank A has 1 token, rank B has 512 tokens.
        const auto p_small = make_params(8, 256, 512, 1, 8, 7168, 2048, MmaKind::MXFP8FP4, true, 32,
                                         false, true, false, false, true, true, 0, std::nullopt, arch);
        auto p_large = p_small;
        p_large.num_tokens = 512;

        const auto l_small = get_mega_moe_legality(arch, p_small);
        const auto l_large = get_mega_moe_legality(arch, p_large);
        DG_HOST_ASSERT(l_small.can_use_custom_combine == l_large.can_use_custom_combine);
        DG_HOST_ASSERT(l_small.can_use_atomic_peers == l_large.can_use_atomic_peers);
        DG_HOST_ASSERT(l_small.can_use_sentinel_peers == l_large.can_use_sentinel_peers);
        DG_HOST_ASSERT(l_small.can_use_extended_sentinel == l_large.can_use_extended_sentinel);
        DG_HOST_ASSERT(l_small.max_sentinel_tokens == l_large.max_sentinel_tokens);
        DG_HOST_ASSERT(l_small.ring_covers_full_pool == l_large.ring_covers_full_pool);
        DG_HOST_ASSERT(l_small.is_block_m_256_legal == l_large.is_block_m_256_legal);

        const auto c_small = select_mega_moe_config(arch, p_small, atomic_env);
        const auto c_large = select_mega_moe_config(arch, p_large, atomic_env);
        DG_HOST_ASSERT(c_small.allow_atomic_peers and c_large.allow_atomic_peers);
        DG_HOST_ASSERT(c_small.use_in_kernel_combine and not c_large.use_in_kernel_combine);
        DG_HOST_ASSERT(c_small.dispatch_mode != MegaMoEDispatchMode::General);
        DG_HOST_ASSERT(c_large.dispatch_mode == MegaMoEDispatchMode::General);
    }
}

static void check_legality_boundaries() {
    const auto base = make_params(32, 576, 512, 16, 8, 7168, 3072, MmaKind::MXFP8FP4);
    const auto base_legal = get_mega_moe_legality(SM10xArch::SM107, base);
    DG_HOST_ASSERT(base_legal.can_use_sentinel_peers);
    DG_HOST_ASSERT(base_legal.can_use_extended_sentinel);
    DG_HOST_ASSERT(base_legal.max_sentinel_tokens == layout::kMaxExtendedDispatchTokens);
    DG_HOST_ASSERT(base_legal.can_use_atomic_peers);

    // Sentinel negative boundaries.
    {
        auto p = base; p.num_ranks = 1; p.num_experts = 18;
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_sentinel_peers);
    }
    {
        auto p = base; p.num_ranks = 64; p.num_experts = 1152;
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_sentinel_peers);
    }
    {
        auto p = base; p.num_topk = 24;
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_sentinel_peers);
    }
    {
        auto p = base; p.hidden = 7040;
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_sentinel_peers);
    }
    {
        auto p = base; p.has_shared = true;
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_custom_combine);
    }
    {
        auto p = base; p.use_fp8_combine = true;
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_custom_combine);
    }
    {
        auto p = base; p.with_post_expert_norm = true;
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_custom_combine);
    }
    {
        auto p = base; p.num_ring_tokens = static_cast<int>(layout::MegaMoESignals::kNumMaxRingBlocks) * 8;
        const auto l = get_mega_moe_legality(SM10xArch::SM107, p);
        DG_HOST_ASSERT(not l.can_use_sentinel_peers);
        DG_HOST_ASSERT(not l.can_use_atomic_peers);
    }
    // Atomic negative boundary: num_topk < 2.
    {
        auto p = base; p.num_topk = 1;
        const auto l = get_mega_moe_legality(SM10xArch::SM107, p);
        DG_HOST_ASSERT(l.can_use_sentinel_peers);
        DG_HOST_ASSERT(not l.can_use_atomic_peers);
    }
    // SIMT pull alignment boundary: token bytes % 512 != 0.
    {
        auto p = make_params(8, 128, 64, 4, 8, 768, 512, MmaKind::MXFP8FP4);
        DG_HOST_ASSERT(not get_mega_moe_legality(SM10xArch::SM107, p).can_use_simt_pull);
    }
    // Default policy / workspace reachability: only SM107 NVFP4.
    DG_HOST_ASSERT(can_use_block_m_256(SM10xArch::SM107, MmaKind::NVFP4));
    DG_HOST_ASSERT(not can_use_block_m_256(SM10xArch::SM103, MmaKind::NVFP4));
    DG_HOST_ASSERT(not can_use_block_m_256(SM10xArch::SM100, MmaKind::NVFP4));
    DG_HOST_ASSERT(not can_use_block_m_256(SM10xArch::SM107, MmaKind::MXFP8FP4));
    DG_HOST_ASSERT(not can_use_block_m_256(SM10xArch::SM107, MmaKind::MXFP4));
    DG_HOST_ASSERT(not can_use_block_m_256(SM10xArch::SM107, MmaKind::BF16));

    // Hard TMEM legality: BF16 fits 512 cols on all SM10x; scaled MMA needs > 512 cols (SM107 only).
    DG_HOST_ASSERT(is_block_m_256_legal(SM10xArch::SM100, MmaKind::BF16));
    DG_HOST_ASSERT(is_block_m_256_legal(SM10xArch::SM103, MmaKind::BF16));
    DG_HOST_ASSERT(is_block_m_256_legal(SM10xArch::SM107, MmaKind::BF16));
    DG_HOST_ASSERT(is_block_m_256_legal(SM10xArch::SM107, MmaKind::MXFP8FP4));
    DG_HOST_ASSERT(is_block_m_256_legal(SM10xArch::SM107, MmaKind::MXFP4));
    DG_HOST_ASSERT(is_block_m_256_legal(SM10xArch::SM107, MmaKind::NVFP4));
    DG_HOST_ASSERT(not is_block_m_256_legal(SM10xArch::SM100, MmaKind::MXFP8FP4));
    DG_HOST_ASSERT(not is_block_m_256_legal(SM10xArch::SM103, MmaKind::MXFP8FP4));
    DG_HOST_ASSERT(not is_block_m_256_legal(SM10xArch::SM100, MmaKind::MXFP4));
    DG_HOST_ASSERT(not is_block_m_256_legal(SM10xArch::SM103, MmaKind::MXFP4));
    DG_HOST_ASSERT(not is_block_m_256_legal(SM10xArch::SM100, MmaKind::NVFP4));
    DG_HOST_ASSERT(not is_block_m_256_legal(SM10xArch::SM103, MmaKind::NVFP4));
}

static void check_arch_policies_and_fallbacks() {
    MegaMoEEnvOverrides env{};

    // BF16: store_block_m_l1 == store_block_m_l2 across all archs.
    for (const auto& arch : {SM10xArch::SM100, SM10xArch::SM103, SM10xArch::SM107}) {
        const auto p = make_params(8, 64, 128, 16, 4, 4096, 1536, MmaKind::BF16, false, 0,
                                   false, true, false, false, false, true, 0, std::nullopt, arch);
        const auto c = select_mega_moe_config(arch, p, env);
        DG_HOST_ASSERT(c.store_block_m_l1 == c.store_block_m_l2);
        DG_HOST_ASSERT(not c.use_simt_pull and c.mainloop == MegaMoEMainloop::Default);
    }

    // SM107 DEP32 wide decode: packed K64 upgrades to block_k=256 and selects block_m=96 at moderate load.
    // num_tokens=128 -> expected = 32*128*8/576 = 56.89, covered = 64.43 -> block_m = 96.
    {
        const auto p = make_params(32, 576, 512, 128, 8, 7168, 3072, MmaKind::MXFP8FP4, true, 32,
                                   false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM107);
        const auto c = select_mega_moe_config(SM10xArch::SM107, p, env);
        DG_HOST_ASSERT(c.mainloop == MegaMoEMainloop::SM107PackedK64);
        DG_HOST_ASSERT(c.block_k == 256);
        DG_HOST_ASSERT(c.block_m == 96);
        DG_HOST_ASSERT(c.dispatch_mode == MegaMoEDispatchMode::MultiRound);
        MegaMoEEnvOverrides tma_env{};
        tma_env.simt_pull = 0;
        DG_HOST_ASSERT(select_mega_moe_config(SM10xArch::SM107, p, tma_env).block_k == 128);
    }
    // SM107 NVFP4 large prefill selects block_m=256.
    {
        const auto p = make_params(8, 64, 1024, 512, 8, 4096, 4096, MmaKind::NVFP4, true, 16,
                                   false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM107);
        const auto c = select_mega_moe_config(SM10xArch::SM107, p, env);
        DG_HOST_ASSERT(c.block_m == 256);
        DG_HOST_ASSERT(c.mainloop == MegaMoEMainloop::SM107K128);
    }
    // SM103 shared-expert decode keeps block_m=64 while non-shared uses smaller tiles.
    {
        const auto p_shared = make_params(8, 256, 512, 16, 8, 7168, 2048, MmaKind::MXFP8FP4, true, 32,
                                          true, true, false, false, false, true, 0, std::nullopt, SM10xArch::SM103);
        const auto p_noshared = make_params(8, 256, 512, 16, 8, 7168, 2048, MmaKind::MXFP8FP4, true, 32,
                                            false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM103);
        DG_HOST_ASSERT(select_mega_moe_config(SM10xArch::SM103, p_shared, env).block_m == 64);
        DG_HOST_ASSERT(select_mega_moe_config(SM10xArch::SM103, p_noshared, env).block_m == 16);
    }
    // SM103 SM103UltraK96 requires >= 3 stages and can be disabled via env override.
    {
        const auto p = make_params(8, 64, 1024, 512, 8, 4096, 4096, MmaKind::NVFP4, true, 16,
                                   false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM103);
        const auto c_default = select_mega_moe_config(SM10xArch::SM103, p, env);
        DG_HOST_ASSERT(c_default.mainloop == MegaMoEMainloop::SM103UltraK96);
        DG_HOST_ASSERT(c_default.num_stages >= 3);
        DG_HOST_ASSERT(not is_mega_moe_mainloop_valid(
            MegaMoEMainloop::SM103UltraK96, SM10xArch::SM103, MmaKind::NVFP4, true, 192, 256, 16, 2));

        MegaMoEEnvOverrides disable_k96_env{};
        disable_k96_env.enable_sm103_k96 = false;
        const auto c_disabled = select_mega_moe_config(SM10xArch::SM103, p, disable_k96_env);
        DG_HOST_ASSERT(c_disabled.mainloop == MegaMoEMainloop::Default);
    }
    // global_num_tokens hint sizes an idle rank from global load.
    {
        const auto p_local = make_params(8, 128, 1024, 1, 8, 4096, 2048, MmaKind::NVFP4, true, 16,
                                         false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM103);
        auto p_global = p_local;
        p_global.global_num_tokens = 4096;
        DG_HOST_ASSERT(select_mega_moe_config(SM10xArch::SM103, p_local, env).block_m <
                       select_mega_moe_config(SM10xArch::SM103, p_global, env).block_m);
    }
    // Env overrides: pull_tokens, l1_lead, l2_async_release, simt_pull.
    {
        // One-shot full-pool pull (4096 / 256 = 16 <= 32) stays at num_pull_tokens == 1.
        const auto p_full = make_params(8, 64, 2048, 512, 8, 4096, 4096, MmaKind::NVFP4, true, 16,
                                        false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM100);
        MegaMoEEnvOverrides ov{};
        ov.simt_pull = 0;
        ov.pull_tokens = 64;  // clamped to <= 32 and SMEM budget
        ov.l1_lead = 1;
        ov.l2_async_release = 0;
        const auto c_full = select_mega_moe_config(SM10xArch::SM100, p_full, ov);
        DG_HOST_ASSERT(not c_full.use_simt_pull);
        DG_HOST_ASSERT(c_full.num_pull_tokens == 1);
        DG_HOST_ASSERT(c_full.use_l1_lead);
        DG_HOST_ASSERT(not c_full.use_async_l2_release);

        // Larger intermediate (9216 / 256 = 36 > 32) exercises batched TMA pull.
        auto p_batched = p_full;
        p_batched.intermediate_hidden = 9216;
        const auto c_batched = select_mega_moe_config(SM10xArch::SM100, p_batched, ov);
        DG_HOST_ASSERT(not c_batched.use_simt_pull);
        DG_HOST_ASSERT(c_batched.num_pull_tokens > 1 and c_batched.num_pull_tokens <= 32);
    }
    // SM107 BF16 keeps normal 228 KiB SMEM and uses 32-row store tiles at BM 192 (from #226).
    // num_tokens=144 -> expected=144, covered=156 -> block_m=192.
    {
        const auto p = make_params(8, 64, 1024, 144, 8, 4096, 2048, MmaKind::BF16, false, 0,
                                   false, true, false, false, false, true, 0, std::nullopt, SM10xArch::SM107);
        MegaMoEEnvOverrides ov{};
        ov.tiles_override = "";
        const auto c_auto = select_mega_moe_config(SM10xArch::SM107, p, ov);
        DG_HOST_ASSERT(c_auto.block_m == 192);
        DG_HOST_ASSERT(c_auto.store_block_m_l1 == 32 and c_auto.store_block_m_l2 == 32);
        DG_HOST_ASSERT(c_auto.smem_size <= SM100ArchSpec::smem_capacity);
        // Even with a tile override, BF16 stays within normal SMEM on SM107.
        ov.tiles_override = "2,192,32,128,2";
        const auto c_ov = select_mega_moe_config(SM10xArch::SM107, p, ov);
        DG_HOST_ASSERT(c_ov.smem_size <= SM100ArchSpec::smem_capacity);
    }
    // Explicit BM256 overrides permitted by hardware TMEM legality when ring_tokens % 256 == 0.
    {
        const int ring_256 = math::align(
            layout::get_num_max_pool_tokens(8, 512, 8, 8), layout::kLCMCandidateBlockMWith256);
        MegaMoEEnvOverrides ov{};
        ov.tiles_override = "2,256,32,128,2";
        for (const auto& arch : {SM10xArch::SM100, SM10xArch::SM103}) {
            const auto p_bf16 = make_params(8, 64, 512, 256, 8, 4096, 2048, MmaKind::BF16, false, 0,
                                            false, true, false, false, false, true, ring_256, std::nullopt, arch);
            const auto c = select_mega_moe_config(arch, p_bf16, ov);
            DG_HOST_ASSERT(c.block_m == 256 and is_mega_moe_config_legal(arch, p_bf16, c));
        }
        ov.tiles_override = "2,256,32,16,128,2";
        const auto p_fp8_107 = make_params(8, 64, 512, 256, 8, 4096, 2048, MmaKind::MXFP8FP4, true, 32,
                                           false, true, false, false, true, true, ring_256, std::nullopt, SM10xArch::SM107);
        const auto c_fp8 = select_mega_moe_config(SM10xArch::SM107, p_fp8_107, ov);
        DG_HOST_ASSERT(c_fp8.block_m == 256 and is_mega_moe_config_legal(SM10xArch::SM107, p_fp8_107, c_fp8));
    }
    // All 4 MMA kinds across all 3 archs pass `is_mega_moe_config_legal`.
    for (const auto& arch : {SM10xArch::SM100, SM10xArch::SM103, SM10xArch::SM107}) {
        for (const auto& mma_kind : {MmaKind::BF16, MmaKind::MXFP8FP4, MmaKind::MXFP4, MmaKind::NVFP4}) {
            const int gran_k = get_sf_gran_k(mma_kind);
            const bool fp4_w = mma_kind != MmaKind::BF16;
            for (const int& nt : {1, 4, 16, 64, 128, 512}) {
                const auto p = make_params(8, 256, 512, nt, 8, 4096, 2048, mma_kind, fp4_w, gran_k,
                                           false, true, false, false, mma_kind != MmaKind::BF16, true,
                                           0, std::nullopt, arch);
                const auto c = select_mega_moe_config(arch, p, env);
                DG_HOST_ASSERT(is_mega_moe_config_legal(arch, p, c));
            }
        }
    }
}

static void check_illegal_configs_rejected() {
    MegaMoEEnvOverrides env{};
    const auto p = make_params(8, 256, 512, 16, 8, 7168, 2048, MmaKind::MXFP8FP4, true, 32,
                               false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM107);
    const auto good = select_mega_moe_config(SM10xArch::SM107, p, env);
    DG_HOST_ASSERT(is_mega_moe_config_legal(SM10xArch::SM107, p, good));

    {
        auto bad = good; bad.store_block_m_l1 = 12;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.num_stages = 1;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.mainloop = MegaMoEMainloop::SM103UltraK96;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.use_in_kernel_combine = true; bad.allow_atomic_peers = false;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.use_l1_lead = true;  // MXFP8FP4 cannot use L1 lead
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto p_unaligned = make_params(8, 128, 64, 4, 8, 768, 512, MmaKind::MXFP8FP4);
        auto bad = select_mega_moe_config(SM10xArch::SM107, p_unaligned, env);
        bad.use_simt_pull = true;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p_unaligned, bad));
    }
    {
        auto p_sm103 = make_params(8, 64, 1024, 512, 8, 4096, 4096, MmaKind::NVFP4, true, 16,
                                   false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM103);
        auto bad = select_mega_moe_config(SM10xArch::SM103, p_sm103, env);
        bad.block_m = 256;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM103, p_sm103, bad));
    }
    // Kernel requires BLOCK_M % 16 == 0 (reject DG_MEGA_MOE_TILES=2,8,8,256,1).
    {
        auto bad = good;
        bad.mainloop = MegaMoEMainloop::Default;
        bad.block_m = 8;
        bad.load_block_m = 4;
        bad.store_block_m_l1 = bad.store_block_m_l2 = 8;
        bad.num_epilogue_threads = 128;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    // Undersized SF ring capacity must be rejected (e.g., unpadded `num_ring_tokens` for block_m == 16).
    {
        auto bad = good;
        DG_HOST_ASSERT(bad.block_m == 16);
        bad.num_sf_ring_tokens = bad.num_ring_tokens;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
        bad.num_sf_ring_tokens = layout::get_num_sf_ring_tokens(bad.num_ring_tokens, bad.block_m) - 1;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    // Actual tile overrides violating kernel MMA, scale, BLOCK_M, and K-divisibility invariants must throw.
    const auto expect_rejected = [](const SM10xArch& arch, const MegaMoEConfigParams& params, const char* tiles) {
        MegaMoEEnvOverrides ov{};
        ov.tiles_override = tiles;
        bool rejected = false;
        try {
            static_cast<void>(select_mega_moe_config(arch, params, ov));
        } catch (const DGException&) {
            rejected = true;
        }
        DG_HOST_ASSERT(rejected);
    };
    {
        const auto p_fp8 = make_params(8, 256, 512, 16, 8, 4096, 2048, MmaKind::MXFP8FP4, true, 32,
                                       false, true, false, false, true, true, 0, std::nullopt, SM10xArch::SM107);
        expect_rejected(SM10xArch::SM107, p_fp8, "2,64,16,64,2");   // BLOCK_K_BYTES = 64 (% 128 != 0)
        expect_rejected(SM10xArch::SM107, p_fp8, "2,8,8,128,1");   // BLOCK_M % 16 != 0
        auto p_gran128 = p_fp8;
        p_gran128.gran_k = 128;
        expect_rejected(SM10xArch::SM107, p_gran128, "2,64,16,256,2");  // blockwise-128 requires BLOCK_K == 128
        auto p_bad_inter = p_fp8;
        p_bad_inter.intermediate_hidden = 2176;
        expect_rejected(SM10xArch::SM107, p_bad_inter, "2,64,16,256,2");  // intermediate_hidden % block_k != 0
        auto p_bad_hidden_sf = p_fp8;
        p_bad_hidden_sf.gran_k = 128;
        p_bad_hidden_sf.hidden = 4352;
        expect_rejected(SM10xArch::SM107, p_bad_hidden_sf, "2,64,16,128,2");  // hidden % (4 * gran_k) != 0
        auto p_bad_inter_sf = p_fp8;
        p_bad_inter_sf.gran_k = 128;
        p_bad_inter_sf.intermediate_hidden = 640;
        expect_rejected(SM10xArch::SM107, p_bad_inter_sf, "2,64,16,128,2");   // intermediate_hidden % (4 * gran_k) != 0
        expect_rejected(SM10xArch::SM107, p_fp8, "2,64,8,128,4");  // 512 epilogue threads exceeds register budget

        const auto p_bf16 = make_params(8, 64, 128, 16, 4, 4096, 1536, MmaKind::BF16, false, 0,
                                        false, true, false, false, false, true, 0, std::nullopt, SM10xArch::SM107);
        expect_rejected(SM10xArch::SM107, p_bf16, "2,64,16,8,128,2");  // BF16 requires store_block_m_l1 == store_block_m_l2

        const int ring_256 = math::align(
            layout::get_num_max_pool_tokens(8, 512, 8, 8), layout::kLCMCandidateBlockMWith256);
        const auto p_fp8_103 = make_params(8, 64, 512, 256, 8, 4096, 2048, MmaKind::MXFP8FP4, true, 32,
                                           false, true, false, false, true, true, ring_256, std::nullopt, SM10xArch::SM103);
        const auto p_nvfp4_100 = make_params(8, 64, 512, 256, 8, 4096, 2048, MmaKind::NVFP4, true, 16,
                                             false, true, false, false, true, true, ring_256, std::nullopt, SM10xArch::SM100);
        expect_rejected(SM10xArch::SM103, p_fp8_103, "2,256,32,16,128,2");    // scaled MMA BM256 > 512 TMEM cols
        expect_rejected(SM10xArch::SM100, p_nvfp4_100, "2,256,32,16,128,2");  // scaled MMA BM256 > 512 TMEM cols
    }
    // Config fields must match cfg/legal, pipeline stages <= 32, smem_size > 0, and dispatch_mode bounds.
    {
        auto bad = good; bad.gran_k = 16;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.num_bytes_per_pull = 1;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.num_ring_tokens = bad.block_m;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.num_stages = 33;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto bad = good; bad.smem_size = 0;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p, bad));
    }
    {
        auto p_large = p; p_large.num_tokens = 512;
        const auto c_large = select_mega_moe_config(SM10xArch::SM107, p_large, env);
        DG_HOST_ASSERT(c_large.dispatch_mode == MegaMoEDispatchMode::General);
        auto bad = c_large; bad.dispatch_mode = MegaMoEDispatchMode::SingleRound;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p_large, bad));
        bad.dispatch_mode = MegaMoEDispatchMode::MultiRound;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p_large, bad));
    }
    {
        auto p_multi = p; p_multi.num_tokens = 32;  // 32 * 8 = 256 > 128 dispatch threads
        const auto c_multi = select_mega_moe_config(SM10xArch::SM107, p_multi, env);
        DG_HOST_ASSERT(c_multi.dispatch_mode == MegaMoEDispatchMode::MultiRound);
        auto bad = c_multi; bad.dispatch_mode = MegaMoEDispatchMode::SingleRound;
        DG_HOST_ASSERT(not is_mega_moe_config_legal(SM10xArch::SM107, p_multi, bad));
    }
}

static void check_lazy_arch_and_env_parsing() {
    // Public queries that do not need the architecture must not initialize CUDA/JIT.
    DG_HOST_ASSERT(std::get<1>(get_block_config_for_mega_moe(
        8, 256, 512, 8, 1, MmaKind::MXFP8FP4, std::nullopt)) == 16);
    DG_HOST_ASSERT(not can_use_block_m_256(MmaKind::BF16));
    DG_HOST_ASSERT(not can_use_block_m_256(MmaKind::MXFP8FP4));

    // Inapplicable env vars must not be parsed even when set to invalid empty strings.
    const char* env_vars[] = {
        "DG_MEGA_MOE_SM107_K64",
        "DG_MEGA_MOE_SM107_K128",
        "DG_MEGA_MOE_SM103_K96",
        "DG_MEGA_MOE_SIMT_PULL",
        "DG_MEGA_MOE_IN_KERNEL_COMBINE",
        "DG_MEGA_MOE_PULL_TOKENS",
        "DG_MEGA_MOE_L1_LEAD",
    };
    for (const char* name : env_vars)
        DG_HOST_ASSERT(setenv(name, "", 1) == 0);
    const auto p_bf16 = make_params(8, 64, 128, 16, 4, 4096, 1536, MmaKind::BF16, false, 0,
                                    false, true, false, false, false, true, 0, std::nullopt, SM10xArch::SM107);
    const auto c_bf16 = select_mega_moe_config(SM10xArch::SM107, p_bf16, MegaMoEEnvOverrides::from_env());
    DG_HOST_ASSERT(c_bf16.mainloop == MegaMoEMainloop::Default and not c_bf16.use_simt_pull);

    // MXFP8FP4 on SM107 with packed K64 + SIMT pull + allow_in_kernel_combine=false ignores inapplicable overrides.
    DG_HOST_ASSERT(unsetenv("DG_MEGA_MOE_SM107_K64") == 0);
    DG_HOST_ASSERT(unsetenv("DG_MEGA_MOE_SIMT_PULL") == 0);
    const auto p_fp8 = make_params(8, 256, 512, 16, 8, 7168, 2048, MmaKind::MXFP8FP4, true, 32,
                                   false, true, false, false, false, true, 0, std::nullopt, SM10xArch::SM107);
    const auto c_fp8 = select_mega_moe_config(SM10xArch::SM107, p_fp8, MegaMoEEnvOverrides::from_env());
    DG_HOST_ASSERT(c_fp8.mainloop == MegaMoEMainloop::SM107PackedK64 and c_fp8.use_simt_pull);

    for (const char* name : env_vars)
        DG_HOST_ASSERT(unsetenv(name) == 0);
}

extern "C" int run_sm100_config_tests() {
    try {
        check_lazy_arch_and_env_parsing();
        check_collective_invariance();
        check_legality_boundaries();
        check_arch_policies_and_fallbacks();
        check_illegal_configs_rejected();
        std::cout << "SM100_MEGA_MOE_CONFIG_PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
'''


@unittest.skipUnless(sys.platform.startswith('linux'), 'requires Linux CUDA build dependencies')
class TestSM100MegaMoEConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if CUDA_HOME is None or shutil.which(os.environ.get('CXX', 'c++')) is None:
            raise unittest.SkipTest('requires a CUDA toolkit and C++ compiler')
        repo = Path(__file__).resolve().parents[2]
        directory = tempfile.TemporaryDirectory(prefix='deep-gemm-sm100-config-')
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

    def test_legality_and_policy(self):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('DG_MEGA_MOE_') and k != 'DG_PRINT_CONFIGS'}
        env['DG_USE_PYTORCH_CUBLASLT_HANDLE'] = '1'
        env['CUDA_VISIBLE_DEVICES'] = ''
        child = '''\
import ctypes
import sys
import torch
probe = ctypes.CDLL(sys.argv[1])
probe.run_sm100_config_tests.restype = ctypes.c_int
raise SystemExit(probe.run_sm100_config_tests())
'''
        result = subprocess.run([sys.executable, '-c', child, str(self.probe)],
                                env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('SM100_MEGA_MOE_CONFIG_PASS', result.stdout)


if __name__ == '__main__':
    unittest.main()
