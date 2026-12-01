#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/math.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

namespace sm100_bf16x2_hc_prenorm_detail {

template <uint32_t kSwizzleMode, uint32_t kSwizzleBase = 16>
CUTLASS_DEVICE
uint32_t get_swizzled_smem_offset(const uint32_t& offset, const uint32_t& lane_idx) {
    const auto bank_group_idx = offset + lane_idx * (kSwizzleMode / kSwizzleBase);
    constexpr uint32_t kNumBankGroups = 128 / kSwizzleBase;
    constexpr bool kHasShortcut = (kSwizzleMode / kSwizzleBase) == kNumBankGroups;
    auto row = kHasShortcut ? (offset / kNumBankGroups + lane_idx) : (bank_group_idx / kNumBankGroups);
    auto col = kHasShortcut ? offset : (bank_group_idx % kNumBankGroups);
    col ^= row % (kSwizzleMode / kSwizzleBase);
    return row * 128 + col * kSwizzleBase;
}

CUTLASS_DEVICE void split_fp32x2_to_bf16x2(const float2& f, uint32_t& hi_u, uint32_t& mid_u) {
    const nv_bfloat162 hi = __float22bfloat162_rn(f);
    const float2 hi_f = __bfloat1622float2(hi);
    const nv_bfloat162 mid = __float22bfloat162_rn(make_float2(f.x - hi_f.x, f.y - hi_f.y));
    hi_u = *reinterpret_cast<const uint32_t*>(&hi);
    mid_u = *reinterpret_cast<const uint32_t*>(&mid);
}

} // namespace sm100_bf16x2_hc_prenorm_detail

template <uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kNumSplits, uint32_t kNumLeaves,
          uint32_t kSwizzleCDMode,
          uint32_t kNumStages, uint32_t kNumCastStages,
          uint32_t kNumMMAThreads, uint32_t kNumCastAndReduceThreads, uint32_t kNumEpilogueThreads>
CUTLASS_GLOBAL void __launch_bounds__(kNumMMAThreads + kNumCastAndReduceThreads + kNumEpilogueThreads, 1)
sm100_bf16x2_hc_prenorm_gemm_impl(const uint32_t shape_m,
                                  const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                                  const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                                  const __grid_constant__ cute::TmaDescriptor tensor_map_d,
                                  float* sqr_sum) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using sm100_bf16x2_hc_prenorm_detail::get_swizzled_smem_offset;
    using sm100_bf16x2_hc_prenorm_detail::split_fp32x2_to_bf16x2;

    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBFP32Mode = 128;
    constexpr uint32_t kSwizzleBBF16Mode = 128;
    constexpr auto kMajorA = cute::UMMA::Major::K;
    constexpr auto kMajorB = cute::UMMA::Major::K;
    constexpr uint32_t kNumKBlocks = SHAPE_K / BLOCK_K;
    constexpr uint32_t kLeavesPerSplit = kNumLeaves / kNumSplits;
    constexpr uint32_t kBlocksPerLeaf = kNumKBlocks / kNumLeaves;
    constexpr uint32_t kNumBlocksPerSplit = kLeavesPerSplit * kBlocksPerLeaf;
    constexpr uint32_t kR4Levels =
        kLeavesPerSplit == 1 ? 0 : (kLeavesPerSplit == 4 ? 1 : (kLeavesPerSplit == 16 ? 2 : 3));
    constexpr uint32_t kNumAccumStages = kLeavesPerSplit == 1 ? 1 : 2;
    constexpr bool kDedicatedEpilogueWG = kR4Levels > 0;

    DG_STATIC_ASSERT(BLOCK_M == 64 or BLOCK_M == 128, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == 16 or BLOCK_N == 32, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K == 64, "Invalid block K");
    DG_STATIC_ASSERT(SHAPE_K % (kNumLeaves * BLOCK_K) == 0, "K must divide evenly into leaves");
    DG_STATIC_ASSERT(kNumLeaves % kNumSplits == 0, "num_splits must divide num_leaves");
    DG_STATIC_ASSERT(kLeavesPerSplit == 1 or kLeavesPerSplit == 4 or kLeavesPerSplit == 16 or kLeavesPerSplit == 64,
                     "Invalid radix-4 leaf count per split");
    DG_STATIC_ASSERT(kNumCastStages >= 2 and kNumCastStages <= kNumStages, "Invalid cast stages");
    DG_STATIC_ASSERT(kSwizzleCDMode / sizeof(float) == BLOCK_N, "Invalid block N");
    DG_STATIC_ASSERT(kNumMMAThreads == 128 and kNumCastAndReduceThreads == 128, "Invalid warp group sizes");
    DG_STATIC_ASSERT(kNumEpilogueThreads == (kDedicatedEpilogueWG ? 128 : 0), "Invalid epilogue threads");

    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto lane_idx = ptx::get_lane_idx();

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    constexpr uint32_t SMEM_CD_SIZE = BLOCK_M * kSwizzleCDMode;
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(cutlass::bfloat16_t);
    constexpr uint32_t SMEM_B_FP32_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(float);
    constexpr uint32_t SMEM_B_BF16_SIZE_PER_STAGE = (2 * BLOCK_N) * BLOCK_K * sizeof(cutlass::bfloat16_t);
    DG_STATIC_ASSERT(SMEM_CD_SIZE % 1024 == 0, "SMEM CD must be 1024B aligned");
    DG_STATIC_ASSERT(SMEM_A_SIZE_PER_STAGE % 1024 == 0, "SMEM A must be 1024B aligned");
    DG_STATIC_ASSERT(SMEM_B_FP32_SIZE_PER_STAGE % 1024 == 0, "SMEM B FP32 must be 1024B aligned");
    DG_STATIC_ASSERT(SMEM_B_BF16_SIZE_PER_STAGE % 1024 == 0, "SMEM B BF16 must be 1024B aligned");

    constexpr uint32_t kTmemAccumStride = 2 * BLOCK_N;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumStages * kTmemAccumStride>();
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    if (warp_idx == 0 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_d);
    }

    auto smem_cd = reinterpret_cast<float*>(smem_buffer);
    auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b_fp32 = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE +
                                        i * SMEM_B_FP32_SIZE_PER_STAGE);
    });
    auto smem_b_bf16 = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<cutlass::bfloat16_t*>(
            smem_buffer + SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_FP32_SIZE_PER_STAGE) +
            i * SMEM_B_BF16_SIZE_PER_STAGE);
    });

    auto barrier_start_ptr = reinterpret_cast<Barrier*>(
        smem_buffer + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_FP32_SIZE_PER_STAGE) +
        kNumCastStages * SMEM_B_BF16_SIZE_PER_STAGE);
    auto full_barriers       = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });
    auto empty_mma_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });
    auto empty_sq_barriers   = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumStages * 2 + i; });
    auto full_cast_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumStages * 3 + i; });
    auto empty_cast_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumStages * 3 + kNumCastStages + i; });
    auto tmem_full_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumStages * 3 + kNumCastStages * 2 + i; });
    auto tmem_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumStages * 3 + kNumCastStages * 2 + kNumAccumStages + i; });
    auto tmem_ptr_in_smem    = reinterpret_cast<uint32_t*>(barrier_start_ptr + kNumStages * 3 + kNumCastStages * 2 + kNumAccumStages * 2);

    if (warp_idx == 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_mma_barriers[i]->init(1);
            empty_sq_barriers[i]->init(kNumCastAndReduceThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumCastStages; ++ i) {
            full_cast_barriers[i]->init(kNumCastAndReduceThreads);
            empty_cast_barriers[i]->init(1);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumAccumStages; ++ i) {
            tmem_full_barriers[i]->init(1);
            if constexpr (kDedicatedEpilogueWG)
                tmem_empty_barriers[i]->init(kNumEpilogueThreads);
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        ptx::Allocator1Sm().allocate(kNumTmemCols, tmem_ptr_in_smem);
    }
    __syncthreads();
    const uint32_t tmem_base = *tmem_ptr_in_smem;

    const uint32_t block_idx = __shfl_sync(0xffffffff, blockIdx.x, 0);
    const uint32_t m_block_idx = block_idx / kNumSplits;
    const uint32_t k_split_idx = block_idx % kNumSplits;
    const uint32_t k_offset = k_split_idx * kNumBlocksPerSplit * BLOCK_K;
    const uint32_t m_offset = shape_m * k_split_idx;

    cudaGridDependencySynchronize();

    if (warp_idx < 4) {
        if (warp_idx == 0 and cute::elect_one_sync()) {
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            for (uint32_t s = 0; s < kNumBlocksPerSplit; ++ s) {
                const uint32_t stage_idx = s % kNumStages;
                const uint32_t empty_phase = ((s / kNumStages) & 1) ^ 1;
                empty_mma_barriers[stage_idx]->wait(empty_phase);
                empty_sq_barriers[stage_idx]->wait(empty_phase);

                const uint32_t k_idx = k_offset + s * BLOCK_K;
                tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode>(
                    &tensor_map_a, full_barriers[stage_idx], smem_a[stage_idx], k_idx, m_idx);
                tma::copy<BLOCK_K, BLOCK_N, kSwizzleBFP32Mode>(
                    &tensor_map_b, full_barriers[stage_idx], smem_b_fp32[stage_idx], k_idx, 0);

                constexpr uint32_t kNumArrivalBytes = SMEM_A_SIZE_PER_STAGE + SMEM_B_FP32_SIZE_PER_STAGE;
                full_barriers[stage_idx]->arrive_and_expect_tx(kNumArrivalBytes);
            }
        } else if (warp_idx == 1) {
            constexpr uint32_t UMMA_M = BLOCK_M;
            constexpr uint32_t UMMA_N = 2 * BLOCK_N;
            constexpr uint32_t UMMA_K = 16;
            auto instr_desc = cute::UMMA::make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float,
                                                          UMMA_M, UMMA_N, kMajorA, kMajorB>();
            const auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);

            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<kMajorA, BLOCK_M, BLOCK_K, kSwizzleAMode>(smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<kMajorB, UMMA_N, BLOCK_K, kSwizzleBBF16Mode>(smem_b_bf16[0], 0, 0);
            const uint32_t a_desc_lo = lane_idx < kNumStages ? a_desc.lo + lane_idx * SMEM_A_SIZE_PER_STAGE / 16 : 0u;
            const uint32_t b_desc_lo = lane_idx < kNumCastStages ? b_desc.lo + lane_idx * SMEM_B_BF16_SIZE_PER_STAGE / 16 : 0u;

            uint32_t s = 0;
            for (uint32_t leaf = 0; leaf < kLeavesPerSplit; ++ leaf) {
                const uint32_t acc_stage_idx = leaf % kNumAccumStages;
                if constexpr (kDedicatedEpilogueWG) {
                    const uint32_t acc_phase = (leaf / kNumAccumStages) & 1;
                    tmem_empty_barriers[acc_stage_idx]->wait(acc_phase ^ 1);
                    ptx::tcgen05_after_thread_sync();
                }

                for (uint32_t kb = 0; kb < kBlocksPerLeaf; ++ kb, ++ s) {
                    const uint32_t stage_idx = s % kNumStages;
                    const uint32_t cast_stage_idx = s % kNumCastStages;
                    full_cast_barriers[cast_stage_idx]->wait((s / kNumCastStages) & 1);
                    ptx::tcgen05_after_thread_sync();

                    const uint32_t a_desc_base_lo = __shfl_sync(0xffffffff, a_desc_lo, static_cast<int>(stage_idx));
                    const uint32_t b_desc_base_lo = __shfl_sync(0xffffffff, b_desc_lo, static_cast<int>(cast_stage_idx));
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t k = 0; k < BLOCK_K / UMMA_K; ++ k) {
                            a_desc.lo = mma::sm100::advance_umma_desc_lo<kMajorA, BLOCK_M, kSwizzleAMode, cutlass::bfloat16_t>(
                                a_desc_base_lo, 0, k * UMMA_K);
                            b_desc.lo = mma::sm100::advance_umma_desc_lo<kMajorB, UMMA_N, kSwizzleBBF16Mode, cutlass::bfloat16_t>(
                                b_desc_base_lo, 0, k * UMMA_K);
                            ptx::SM100_MMA_F16BF16_SS::fma(
                                a_desc, b_desc, tmem_base + acc_stage_idx * kTmemAccumStride,
                                kb > 0 or k > 0, runtime_instr_desc);
                        }
                    }
                    __syncwarp();

                    cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(empty_cast_barriers[cast_stage_idx]));
                    cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(empty_mma_barriers[stage_idx]));
                }
                cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(tmem_full_barriers[acc_stage_idx]));
            }
        }

        if constexpr (not kDedicatedEpilogueWG) {
            tmem_full_barriers[0]->wait(0);
            ptx::tcgen05_after_thread_sync();

            constexpr uint32_t kUsedN = math::constexpr_align(SHAPE_N, 8u);
            constexpr uint32_t kNumChunks = kUsedN / 8;
            #pragma unroll
            for (uint32_t chunk = 0; chunk < kNumChunks; ++ chunk) {
                uint32_t hi_u[8], mid_u[8];
                const uint32_t col_base = tmem_base + chunk * 8;
                ptx::tmem_load_32dp32b<8>(col_base, hi_u);
                ptx::tmem_load_32dp32b<8>(col_base + BLOCK_N, mid_u);
                cutlass::arch::fence_view_async_tmem_load();

                #pragma unroll
                for (uint32_t sub = 0; sub < 2; ++ sub) {
                    uint32_t sum_u[4];
                    #pragma unroll
                    for (uint32_t c = 0; c < 4; ++ c)
                        sum_u[c] = __float_as_uint(__uint_as_float(hi_u[sub * 4 + c]) + __uint_as_float(mid_u[sub * 4 + c]));
                    auto* smem_ptr = reinterpret_cast<uint8_t*>(smem_cd) +
                                     warp_idx * (BLOCK_M / 4) * kSwizzleCDMode +
                                     get_swizzled_smem_offset<kSwizzleCDMode>(chunk * 2 + sub, lane_idx);
                    if (BLOCK_M == 128 or (BLOCK_M == 64 and lane_idx < 16))
                        ptx::st_shared(smem_ptr, sum_u[0], sum_u[1], sum_u[2], sum_u[3]);
                    if constexpr (BLOCK_M == 64)
                        __syncwarp();
                }
            }

            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumMMAThreads, 0);
            if (warp_idx == 0 and cute::elect_one_sync()) {
                if constexpr (kNumSplits == 1) {
                    cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_cd, 0, m_block_idx * BLOCK_M);
                } else {
                    cute::SM90_TMA_STORE_3D::copy(&tensor_map_d, smem_cd, 0, m_block_idx * BLOCK_M, k_split_idx);
                }
                cute::tma_store_arrive();
            }
            if (warp_idx == 1)
                ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);
        }
    } else if (warp_idx < 8) {
        constexpr uint32_t BLOCK_M_PER_WARP = BLOCK_M / 4;
        constexpr uint32_t kNumRowGroups = BLOCK_M_PER_WARP / 16;
        constexpr uint32_t kNumLoads = BLOCK_K / 8;
        constexpr uint32_t kCastIters = (BLOCK_N * 8) / kNumCastAndReduceThreads;
        const uint32_t sub_warp_idx = warp_idx - 4;
        const uint32_t cast_tid = sub_warp_idx * 32 + lane_idx;

        float q_acc[kNumRowGroups][2] = {};
        float g1_q[kNumRowGroups][2] = {};
        float g2_q[kNumRowGroups][2] = {};
        float g3_q[kNumRowGroups][2] = {};

        uint32_t s = 0;
        for (uint32_t leaf = 0; leaf < kLeavesPerSplit; ++ leaf) {
            float2 leaf_sum[kNumRowGroups][2] = {};
            for (uint32_t kb = 0; kb < kBlocksPerLeaf; ++ kb, ++ s) {
                const uint32_t stage_idx = s % kNumStages;
                const uint32_t cast_stage_idx = s % kNumCastStages;
                full_barriers[stage_idx]->wait((s / kNumStages) & 1);

                // Split B FP32 -> BF16x2 first so UMMA starts immediately, overlapping with sqr_sum.
                uint32_t hi_u[kCastIters][4];
                uint32_t mid_u[kCastIters][4];
                const auto* smem_b_src = reinterpret_cast<const uint8_t*>(smem_b_fp32[stage_idx]);
                #pragma unroll
                for (uint32_t c = 0; c < kCastIters; ++ c) {
                    const uint32_t idx = c * kNumCastAndReduceThreads + cast_tid;
                    const uint32_t r = idx >> 3;
                    const uint32_t bg_out = idx & 7;
                    const uint32_t atom = bg_out >> 2;
                    const uint32_t bg0 = (bg_out & 3) * 2;
                    const uint32_t src_base = atom * (BLOCK_N * 128) + r * 128;
                    const float4 v0 = ptx::ld_shared(reinterpret_cast<const float4*>(
                        smem_b_src + src_base + (bg0 ^ (r & 7)) * 16));
                    const float4 v1 = ptx::ld_shared(reinterpret_cast<const float4*>(
                        smem_b_src + src_base + ((bg0 + 1) ^ (r & 7)) * 16));
                    split_fp32x2_to_bf16x2(make_float2(v0.x, v0.y), hi_u[c][0], mid_u[c][0]);
                    split_fp32x2_to_bf16x2(make_float2(v0.z, v0.w), hi_u[c][1], mid_u[c][1]);
                    split_fp32x2_to_bf16x2(make_float2(v1.x, v1.y), hi_u[c][2], mid_u[c][2]);
                    split_fp32x2_to_bf16x2(make_float2(v1.z, v1.w), hi_u[c][3], mid_u[c][3]);
                }

                empty_cast_barriers[cast_stage_idx]->wait(((s / kNumCastStages) & 1) ^ 1);

                auto* smem_b_dst = reinterpret_cast<uint8_t*>(smem_b_bf16[cast_stage_idx]);
                #pragma unroll
                for (uint32_t c = 0; c < kCastIters; ++ c) {
                    const uint32_t idx = c * kNumCastAndReduceThreads + cast_tid;
                    const uint32_t r = idx >> 3;
                    const uint32_t bg_out = idx & 7;
                    const uint32_t swizzled_bg = (bg_out ^ (r & 7)) * 16;
                    ptx::st_shared(smem_b_dst + r * 128 + swizzled_bg,
                                   hi_u[c][0], hi_u[c][1], hi_u[c][2], hi_u[c][3]);
                    ptx::st_shared(smem_b_dst + (BLOCK_N + r) * 128 + swizzled_bg,
                                   mid_u[c][0], mid_u[c][1], mid_u[c][2], mid_u[c][3]);
                }

                cutlass::arch::fence_view_async_shared();
                full_cast_barriers[cast_stage_idx]->arrive();

                #pragma unroll
                for (uint32_t g = 0; g < kNumRowGroups; ++ g) {
                    uint32_t input_values[2][kNumLoads];
                    const auto smem_base_ptr = reinterpret_cast<uint8_t*>(smem_a[stage_idx]) +
                                               (sub_warp_idx * BLOCK_M_PER_WARP + g * 16) * kSwizzleAMode;
                    #pragma unroll
                    for (uint32_t load_idx = 0; load_idx < kNumLoads; load_idx += 2) {
                        const auto smem_ptr = smem_base_ptr +
                                              get_swizzled_smem_offset<kSwizzleAMode>(load_idx + lane_idx / 16, lane_idx % 16);
                        ptx::SM90_U32x4_LDSM_N::copy(input_values[0][load_idx], input_values[1][load_idx],
                                                     input_values[0][load_idx + 1], input_values[1][load_idx + 1], smem_ptr);
                    }
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumLoads; ++ i) {
                        #pragma unroll
                        for (uint32_t u = 0; u < 2; ++ u) {
                            ptx::accumulate_square(leaf_sum[g][u], *reinterpret_cast<nv_bfloat162*>(&input_values[u][i]));
                        }
                    }
                }
                empty_sq_barriers[stage_idx]->arrive();
            }

            #pragma unroll
            for (uint32_t g = 0; g < kNumRowGroups; ++ g) {
                #pragma unroll
                for (uint32_t u = 0; u < 2; ++ u) {
                    const float leaf_q = math::warp_reduce_sum<4>(leaf_sum[g][u].x + leaf_sum[g][u].y);
                    if constexpr (kR4Levels == 0) {
                        q_acc[g][u] = leaf_q;
                    } else {
                        g1_q[g][u] += leaf_q;
                        if constexpr (kR4Levels >= 2) {
                            if ((leaf & 3u) == 3u) {
                                g2_q[g][u] += g1_q[g][u];
                                g1_q[g][u] = 0.0f;
                                if constexpr (kR4Levels >= 3) {
                                    if ((leaf & 15u) == 15u) {
                                        g3_q[g][u] += g2_q[g][u];
                                        g2_q[g][u] = 0.0f;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t g = 0; g < kNumRowGroups; ++ g) {
            #pragma unroll
            for (uint32_t u = 0; u < 2; ++ u) {
                const uint32_t m_idx = m_block_idx * BLOCK_M + sub_warp_idx * BLOCK_M_PER_WARP + g * 16 + lane_idx / 4 + u * 8;
                if (lane_idx % 4 == 0 and m_idx < shape_m) {
                    const float out_q = kR4Levels == 0 ? q_acc[g][u] :
                                        (kR4Levels == 1 ? g1_q[g][u] :
                                        (kR4Levels == 2 ? g2_q[g][u] : g3_q[g][u]));
                    sqr_sum[m_offset + m_idx] = out_q;
                }
            }
        }
    } else if constexpr (kDedicatedEpilogueWG) {
        constexpr uint32_t kUsedN = math::constexpr_align(SHAPE_N, 8u);
        constexpr uint32_t kLoadWidth = 8;
        constexpr uint32_t kNumChunks = kUsedN / kLoadWidth;
        const uint32_t ep_warp_idx = warp_idx - 8;

        float g1_m[kUsedN] = {};
        float g2_m[kR4Levels >= 2 ? kUsedN : 1] = {};
        float g3_m[kR4Levels >= 3 ? kUsedN : 1] = {};

        for (uint32_t leaf = 0; leaf < kLeavesPerSplit; ++ leaf) {
            const uint32_t acc_stage_idx = leaf % kNumAccumStages;
            const uint32_t acc_phase = (leaf / kNumAccumStages) & 1;
            tmem_full_barriers[acc_stage_idx]->wait(acc_phase);
            ptx::tcgen05_after_thread_sync();

            #pragma unroll
            for (uint32_t chunk = 0; chunk < kNumChunks; ++ chunk) {
                uint32_t hi_u[kLoadWidth], mid_u[kLoadWidth];
                const uint32_t col_base = tmem_base + acc_stage_idx * kTmemAccumStride + chunk * kLoadWidth;
                ptx::tmem_load_32dp32b<kLoadWidth>(col_base, hi_u);
                ptx::tmem_load_32dp32b<kLoadWidth>(col_base + BLOCK_N, mid_u);
                cutlass::arch::fence_view_async_tmem_load();

                if (chunk == kNumChunks - 1) {
                    ptx::tcgen05_before_thread_sync();
                    tmem_empty_barriers[acc_stage_idx]->arrive();
                }

                #pragma unroll
                for (uint32_t c = 0; c < kLoadWidth; ++ c) {
                    const uint32_t col = chunk * kLoadWidth + c;
                    g1_m[col] += __uint_as_float(hi_u[c]) + __uint_as_float(mid_u[c]);
                    if constexpr (kR4Levels >= 2) {
                        if ((leaf & 3u) == 3u) {
                            g2_m[col] += g1_m[col];
                            g1_m[col] = 0.0f;
                            if constexpr (kR4Levels >= 3) {
                                if ((leaf & 15u) == 15u) {
                                    g3_m[col] += g2_m[col];
                                    g2_m[col] = 0.0f;
                                }
                            }
                        }
                    }
                }
            }
        }

        constexpr uint32_t kNumN4 = kUsedN / 4;
        #pragma unroll
        for (uint32_t i = 0; i < kNumN4; ++ i) {
            uint32_t out_u[4];
            #pragma unroll
            for (uint32_t c = 0; c < 4; ++ c) {
                const uint32_t col = i * 4 + c;
                float v;
                if constexpr (kR4Levels == 1) {
                    v = g1_m[col];
                } else if constexpr (kR4Levels == 2) {
                    v = g2_m[col];
                } else {
                    v = g3_m[col];
                }
                out_u[c] = __float_as_uint(v);
            }
            auto* smem_ptr = reinterpret_cast<uint8_t*>(smem_cd) +
                             ep_warp_idx * (BLOCK_M / 4) * kSwizzleCDMode +
                             get_swizzled_smem_offset<kSwizzleCDMode>(i, lane_idx);
            if (BLOCK_M == 128 or (BLOCK_M == 64 and lane_idx < 16))
                ptx::st_shared(smem_ptr, out_u[0], out_u[1], out_u[2], out_u[3]);
            if constexpr (BLOCK_M == 64)
                __syncwarp();
        }

        cute::tma_store_fence();
        cutlass::arch::NamedBarrier::sync(kNumEpilogueThreads, 0);
        if (ep_warp_idx == 0 and cute::elect_one_sync()) {
            if constexpr (kNumSplits == 1) {
                cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_cd, 0, m_block_idx * BLOCK_M);
            } else {
                cute::SM90_TMA_STORE_3D::copy(&tensor_map_d, smem_cd, 0, m_block_idx * BLOCK_M, k_split_idx);
            }
            cute::tma_store_arrive();
        }
    }

    if constexpr (kDedicatedEpilogueWG) {
        __syncthreads();
        if (warp_idx == 2) {
            ptx::tcgen05_after_thread_sync();
            ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports sm_100f");
#endif
}

} // namespace deep_gemm

#pragma clang diagnostic pop
