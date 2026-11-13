#pragma once

// Split MegaMoE for the AFD M2N topology, derived from
// `sm100_fp8_fp4_mega_moe.cuh`.
//
// The symmetric mega kernel is split into two role kernels over one union
// world of `kNumAGRanks + kNumEGRanks` ranks (AG ranks first):
//   - AG kernel (`sm100_mega_moe_m2n_ag_impl`): send + recv only.  Pushes
//     source token-topk indices and per-expert counts to EG owner ranks,
//     then waits for the EG combine write-back and reduces top-k locally.
//     No GEMM, no TMEM, no cluster.
//   - EG kernel (`sm100_mega_moe_m2n_eg_impl`): recv + experts + send.
//     Pulls quantized tokens/SF/weights from AG ranks via NVLink TMA, runs the
//     block-scaled L1/L2 grouped GEMM pipeline, and pushes BF16 expert outputs
//     into the source AG rank combine buffers.  Sources no tokens and does
//     no local combine reduction.
//
// Each AG publishes one dispatch-ready flag to each EG after writing its
// counts and indices. Each EG then sums the per-expert counts locally.
// Role-specific notifications protect output readiness and buffer reuse.

#include <cstdint>
#include <type_traits>
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier_m2n.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/mega_moe_m2n.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

namespace m2n_detail {
constexpr uint32_t kDispatchGridSyncIndex = 0;
constexpr uint32_t kEpilogueGridSyncIndex = 1;

}  // namespace m2n_detail

// ---------------------------------------------------------------------------
// AG kernel: dispatch send + combine recv only
// ---------------------------------------------------------------------------
template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumTopk,
    uint32_t kNumMaxPoolTokens,
    uint32_t kNumPaddedSFPoolTokens,
    uint32_t kNumDispatchThreads, uint32_t kNumCombineThreads,
    uint32_t kNumSMs,
    uint32_t kNumAGRanks, uint32_t kNumEGRanks,
    bool kTopkIdxIs64,
    bool kUseNVFP4,
    uint32_t kAGPhase = 0,
    uint32_t kNumRanks = kNumAGRanks + kNumEGRanks,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumCombineWarps = kNumCombineThreads / 32,
    uint32_t kNumThreads = kAGPhase == 1 ? kNumDispatchThreads :
                          kAGPhase == 2 ? kNumCombineThreads :
                          kNumDispatchThreads + kNumCombineThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerEGRank = kNumExperts / kNumEGRanks
>
__global__ __launch_bounds__(kNumThreads, 1) void
sm100_mega_moe_m2n_ag_impl(void* y,
                           const nv_bfloat16* hidden_bf16,
                           const void* topk_ids_raw,
                           const float* topk_weights_in,
                           const uint32_t num_tokens,
                           const float output_scale,
                           const float* __restrict__ input_scale,
                           const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    DG_STATIC_ASSERT(kAGPhase <= 2, "Invalid AG phase");
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumCombineThreads % 128 == 0, "Invalid number of combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumEGRanks == 0, "Invalid number of experts or EG ranks");
    DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");

    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Workspaces (must match the EG kernel byte-for-byte)
    const auto workspace = layout::WorkspaceM2N(
        sym_buffer.get_base_ptr(), kNumAGRanks, kNumEGRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk);

    // Buffer layout chain (identical on AG/EG; only the offsets matter here)
    constexpr uint32_t kPacking = kUseNVFP4 ? 2 : 1;
    constexpr uint32_t kGranK = kUseNVFP4 ? 16 : 32;
    constexpr auto fp8_token_layout = layout::Data(kHidden / kPacking);
    constexpr auto bf16_token_layout = layout::Data(kHidden * sizeof(nv_bfloat16));
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden / kPacking);
    constexpr auto fp8_sf_layout = layout::Data(kHidden / kGranK);
    // Pad the allocation tail, not the M-major scale stride.
    constexpr auto fp8_intermediate_sf_layout = layout::Data(
        math::constexpr_align(kIntermediateHidden / kGranK, 16u));
    constexpr auto input_topk_idx_layout = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout = layout::Data(sizeof(float), false);

    const auto input_token_buffer = layout::Buffer(
        fp8_token_layout, 1, kNumMaxTokensPerRank, workspace.get_end_ptr());
    const auto input_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, kNumMaxTokensPerRank, input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer = layout::Buffer(
        input_topk_idx_layout, 1, kNumMaxTokensPerRank, input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(
        input_topk_weights_layout, 1, kNumMaxTokensPerRank, input_topk_idx_buffer.get_end_ptr());
    const auto l1_token_buffer = layout::Buffer(
        fp8_token_layout, 1, kNumMaxPoolTokens, input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, kNumPaddedSFPoolTokens, l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(
        l1_topk_weights_layout, 1, kNumMaxPoolTokens, l1_sf_buffer.get_end_ptr());
    const auto l2_token_buffer = layout::Buffer(
        fp8_intermediate_token_layout, 1, kNumMaxPoolTokens, l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer = layout::Buffer(
        fp8_intermediate_sf_layout, 1, kNumPaddedSFPoolTokens, l2_token_buffer.get_end_ptr());
    const auto combine_token_buffer = layout::Buffer(
        bf16_token_layout, kNumTopk, kNumMaxTokensPerRank, l2_sf_buffer.get_end_ptr());

    // Shared memory: double-buffered combine loads, expert counters, barriers.
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t kNumLoadSlots = 2;
    constexpr uint32_t kCombineSmemBudget = 160 * 1024;
    // Preserve the chunk size to keep combine accumulator register use unchanged.
    constexpr uint32_t kNumChunks =
        (3 * kNumCombineWarps * kNumHiddenBytes <= kCombineSmemBudget) ? 1 : 2;
    constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
    constexpr uint32_t SMEM_CHUNK_SIZE = math::constexpr_align(
        kNumLoadSlots * kNumCombineWarps * kNumChunkBytes, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE = math::constexpr_align<uint32_t>(
        kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);

    const auto smem_expert_count = reinterpret_cast<uint32_t*>(
        smem_buffer + (kAGPhase == 1 ? 0 : SMEM_CHUNK_SIZE));
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(
        smem_buffer + SMEM_CHUNK_SIZE + (kAGPhase == 2 ? 0 : SMEM_EXPERT_COUNT_SIZE));
    auto combine_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });

    // Initialization
    if constexpr (kAGPhase != 2) {
        if (warp_idx == 0 and cute::elect_one_sync())
            ptx::st_shared_bulk(smem_expert_count, kNumExperts * sizeof(uint32_t));
    }
    if constexpr (kAGPhase != 1) {
        if (warp_idx == 1) {
            #pragma unroll
            for (uint32_t i = lane_idx; i < kNumCombineWarps * 2; i += 32)
                combine_barriers[i]->init(1);
            cutlass::arch::fence_barrier_init();
        }
    }
    __syncthreads();

    using topk_idx_t = std::conditional_t<kTopkIdxIs64, int64_t, int32_t>;
    const auto route_ids = static_cast<const topk_idx_t*>(topk_ids_raw);

    using namespace m2n_detail;

    if constexpr (kAGPhase != 2) {
        // Every EG must finish reading and cleaning this lane before it is reused.
        comm::m2n_wait_for_eg<kNumEGRanks, kNumSMs, kDispatchGridSyncIndex>(
            workspace, workspace.get_eg_credit_ptr(), sm_idx, thread_idx,
            [=]() { __syncthreads(); }
        );

        // Credits order all previous ready writes before this reset. The dispatch
        // grid sync publishes it before any EG can consume the next input.
        if (sm_idx == 0) {
            for (uint32_t i = thread_idx; i < kNumEGRanks; i += kNumThreads)
                *workspace.get_eg_ready_ptr(i) = 0;
        }

        // ---- fused activation quant + route metadata staging ----------------
        // BF16 -> FP8/UE8M0 per K32 or packed NVFP4/E4M3 per K16
        // in the LOCAL symmetric buffer, and the top-k weights staged next
        // to them. The grid sync before count publication orders all quantization
        // writes before EG reads these regions remotely.
        {
            constexpr uint32_t kNumGroups = kHidden / kGranK;
            const auto x_base = input_token_buffer.get_base_ptr<uint8_t>();
            const auto sf_base = input_sf_buffer.get_base_ptr<uint8_t>();
            const auto w_base = input_topk_weights_buffer.get_base_ptr<float>();
            // Spread independent quantization groups across the grid, including small batches.
            for (uint32_t g = sm_idx * kNumThreads + thread_idx;
                 g < num_tokens * kNumGroups;
                 g += kNumSMs * kNumThreads) {
                uint4 raw[kGranK / 8];
                const auto src_vec = reinterpret_cast<const uint4*>(hidden_bf16 + g * kGranK);
                #pragma unroll
                for (uint32_t j = 0; j < kGranK / 8; ++ j)
                    raw[j] = __ldg(src_vec + j);
                float vals[kGranK];
                #pragma unroll
                for (uint32_t j = 0; j < kGranK / 8; ++ j) {
                    const auto h = reinterpret_cast<const nv_bfloat16*>(raw + j);
                    #pragma unroll
                    for (uint32_t k = 0; k < 8; ++ k)
                        vals[j * 8 + k] = __bfloat162float(h[k]);
                }
                float amax = kUseNVFP4 ? 0.0f : 1e-4f;
                #pragma unroll
                for (uint32_t k = 0; k < kGranK; ++ k) {
                    if constexpr (kUseNVFP4)
                        vals[k] *= __ldg(input_scale);
                    amax = fmaxf(amax, fabsf(vals[k]));
                }
                if constexpr (kUseNVFP4) {
                    float2 sf, sf_inv;
                    uint2 sf_bits;
                    math::get_nvfp4_sf_and_sf_inv({amax, amax}, sf, sf_inv, sf_bits);
                    sf_base[g] = static_cast<uint8_t>(sf_bits.x);
                    uint2 packed = {};
                    #pragma unroll
                    for (uint32_t k = 0; k < kGranK / 2; ++ k) {
                        reinterpret_cast<uint8_t*>(&packed)[k] = static_cast<uint8_t>(
                            math::cvt_pack_f32_to_e2m1x2(vals[k * 2] * sf_inv.x, vals[k * 2 + 1] * sf_inv.x));
                    }
                    reinterpret_cast<uint2*>(x_base)[g] = packed;
                } else {
                    // ceil-to-UE8M0 of (amax / 448): bump the exponent when any
                    // mantissa bit is set, then scale by the exact power of two.
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    const uint32_t e = ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) ? 1u : 0u);
                    sf_base[g] = static_cast<uint8_t>(e);
                    const float inv_scale = __uint_as_float((254u - e) << 23);
                    uint32_t packed[8];
                    #pragma unroll
                    for (uint32_t k = 0; k < 16; ++ k) {
                        reinterpret_cast<__nv_fp8x2_storage_t*>(packed)[k] = __nv_cvt_float2_to_fp8x2(
                            make_float2(vals[2 * k] * inv_scale, vals[2 * k + 1] * inv_scale),
                            __NV_SATFINITE, __NV_E4M3);
                    }
                    const auto dst_vec = reinterpret_cast<uint4*>(x_base + g * 32);
                    dst_vec[0] = *reinterpret_cast<uint4*>(packed);
                    dst_vec[1] = *reinterpret_cast<uint4*>(packed + 4);
                }
            }
            for (uint32_t i = sm_idx * kNumThreads + thread_idx;
                 i < num_tokens * kNumTopk;
                 i += kNumSMs * kNumThreads)
                w_base[i] = __ldg(topk_weights_in + i);
            __syncthreads();
        }

    }

    // Intra-SM named barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;

    using namespace m2n_detail;

    if (kAGPhase != 2 and warp_idx < kNumDispatchWarps) {
        // ---- dispatch warps: route + push indices + counts -------------------
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                const uint32_t token_idx = i + lane_idx / kNumTopk;
                const uint32_t topk_slot = lane_idx % kNumTopk;
                if (token_idx < num_tokens and lane_idx < kNumActivateLanes) {
                    const auto expert_idx = static_cast<int>(
                        __ldg(route_ids + token_idx * kNumTopk + topk_slot));
                    if (expert_idx >= 0)
                        process(token_idx * kNumTopk + topk_slot, expert_idx);
                }
                __syncwarp();
            }
        };

        // Count experts' tokens
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
           atomicAdd_block(smem_expert_count + expert_idx, 1);
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Get SM offsets in the global send counters
        #pragma unroll
        for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
            // A zero count needs no slot offset; grid sync orders all active SMs.
            if (smem_expert_count[i] == 0)
                continue;
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
            smem_expert_count[i] = static_cast<uint32_t>(
                ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Write source indices into the owner EG rank's slots
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = kNumAGRanks + expert_idx / kNumExpertsPerEGRank;
            const auto dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerEGRank, sym_buffer.rank_idx, dst_slot_idx);
            *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
        });

        // Hand off the peer index stores before the ready publisher's release.
        asm volatile("" ::: "memory");
        comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(
            workspace, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
        );
        asm volatile("" ::: "memory");

        // Overwrite every expert count, including zero counts from empty AGs.
        if (sm_idx == 0) {
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = kNumAGRanks + i / kNumExpertsPerEGRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerEGRank;
                const auto expert_status = *workspace.get_expert_send_count_ptr(i);
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = expert_status & 0xffffffff;
            }
            // The count writers and ready publishers may be different threads.
            asm volatile("" ::: "memory");
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            if (thread_idx < kNumEGRanks) {
                // The peer reads the same allocation through its own mapping.
                asm volatile("fence.proxy.alias;" ::: "memory");
                ptx::st_rel_sys(sym_buffer.map(
                    workspace.get_dispatch_ready_ptr(sym_buffer.rank_idx), kNumAGRanks + thread_idx), 1);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Let combine warps proceed after dispatch publishes ready.
        // EG acquires these flags independently of AG combine.
        if constexpr (kAGPhase == 0)
            ptx::sync_unaligned(kNumDispatchThreads + kNumCombineThreads, kDispatchWithEpilogueBarrierIdx);

        // Clean own send counters for the next call (overlaps combine reduce)
        if (sm_idx == 0) {
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
        }
    } else if constexpr (kAGPhase != 1) {
        // ---- combine warps: wait expert outputs + reduce top-k ---------------
        const auto combine_warp_idx = kAGPhase == 2 ? warp_idx : warp_idx - kNumDispatchWarps;

        // Dispatch published the counts and can now clean its send counters.
        if constexpr (kAGPhase == 0)
            ptx::sync_unaligned(kNumDispatchThreads + kNumCombineThreads, kDispatchWithEpilogueBarrierIdx);

        // Combine: reduce top-k results and write back (same as the symmetric kernel)
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 uint4");
        DG_STATIC_ASSERT(kHidden / kNumChunks <= 32 * 128, "Too many combine registers");

        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (combine_warp_idx + i * kNumCombineWarps) * kNumChunkBytes);
        });
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return combine_barriers[i + combine_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;
        // Only standalone combine spreads token chunks across CTAs.
        constexpr uint32_t kNumItemsPerToken = kAGPhase == 2 ? kNumChunks : 1;
        constexpr uint32_t kNumChunksPerItem = kAGPhase == 2 ? 1 : kNumChunks;
        const uint32_t first_item = kAGPhase == 2
            ? combine_warp_idx * kNumSMs + sm_idx
            : sm_idx * kNumCombineWarps + combine_warp_idx;
        for (uint32_t item_idx = first_item;
             item_idx < num_tokens * kNumItemsPerToken;
             item_idx += kNumSMs * kNumCombineWarps) {
            const uint32_t token_idx = item_idx / kNumItemsPerToken;
            const uint32_t first_chunk = kAGPhase == 2 ? item_idx % kNumChunks : 0;
            const auto expert_idx = lane_idx < kNumTopk
                ? static_cast<int>(__ldg(route_ids + token_idx * kNumTopk + lane_idx))
                : -1;
            const uint32_t total_mask = __ballot_sync(0xffffffff, expert_idx >= 0);

            const auto ready_ptr = workspace.get_eg_ready_ptr(
                expert_idx >= 0 ? static_cast<uint32_t>(expert_idx) / kNumExpertsPerEGRank : 0);
            comm::wait_until(
                [&]() { return __all_sync(0xffffffff, expert_idx < 0 or ptx::ld_acq_sys(ready_ptr) == 1); },
                [&]() { printf("DeepGEMM M2N combine timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });

            for (uint32_t chunk = 0; chunk < kNumChunksPerItem; ++ chunk) {
                const uint32_t chunk_byte_offset = (first_chunk + chunk) * kNumChunkBytes;

                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                float combine_weights[2];

                uint32_t mask = total_mask;
                const auto move_mask_and_load = [&](const uint32_t& i) {
                    if (mask) {
                        const uint32_t slot_idx = __ffs(mask) - 1;
                        mask ^= 1 << slot_idx;
                        if constexpr (kUseNVFP4)
                            combine_weights[i] = __ldg(topk_weights_in + token_idx * kNumTopk + slot_idx);
                        if (cute::elect_one_sync()) {
                            const auto src_ptr = math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot_idx)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                chunk_byte_offset);
                            ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                        }
                        __syncwarp();
                        return true;
                    }
                    return false;
                };

                bool do_reduce = move_mask_and_load(load_stage_idx);
                while (do_reduce) {
                    do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                    combine_load_barriers[load_stage_idx]->wait(combine_phase);
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                        const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                        const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                            if constexpr (kUseNVFP4) {
                                // Weight after FC2 BF16 conversion, without shrinking the FP4 activation.
                                const auto weight = combine_weights[load_stage_idx];
                                const auto weighted = __fmul2_rn(
                                    __bfloat1622float2(bf16_values[l]), {weight, weight});
                                reduced[j * kNumElemsPerUint4 + l] = __fadd2_rn(
                                    reduced[j * kNumElemsPerUint4 + l], weighted);
                            } else {
                                ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                            }
                        }
                    }
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                }

                auto output_ptr = math::advance_ptr<uint4>(
                    y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset);
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    uint4 casted;
                    auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        casted_bf16[l] = __float22bfloat162_rn(__fmul2_rn(
                            reduced[j * kNumElemsPerUint4 + l],
                            {output_scale, output_scale}));

                    output_ptr[j * 32 + lane_idx] = casted;
                }
            }
        }
    }

    if constexpr (kAGPhase == 1) {
        // Other CTAs can exit: only this dispatch CTA waits for EG outputs,
        // without reserving the combine shared memory or registers.
        if (sm_idx == 0 and warp_idx == 0) {
            comm::wait_until(
                [&]() {
                    bool ready = true;
                    for (uint32_t rank = lane_idx; rank < kNumEGRanks; rank += 32)
                        ready &= ptx::ld_acq_sys(workspace.get_eg_ready_ptr(rank)) == 1;
                    return __all_sync(0xffffffff, ready);
                },
                [&]() {
                    if (lane_idx == 0)
                        printf("DeepGEMM M2N dispatch ready timeout: rank=%u\n", sym_buffer.rank_idx);
                });
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

// ---------------------------------------------------------------------------
// EG kernel: dispatch recv + expert MLP + combine send
// ---------------------------------------------------------------------------
template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumMaxPoolTokens,
    uint32_t kNumPaddedSFPoolTokens,
    uint32_t kNumStages,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumDispatchPullStages, uint32_t kNumPullWarps,
    uint32_t kNumSMs,
    uint32_t kNumAGRanks, uint32_t kNumEGRanks,
    float kActivationClamp,
    bool kFastMath,
    bool kUseFP8Weights,
    bool kUseSwiGLUOAI,
    bool kUseSitu,
    uint32_t kNumLanes,
    bool kUseNVFP4,
    uint32_t kNumRanks = kNumAGRanks + kNumEGRanks,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumEGRanks
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_mega_moe_m2n_eg_impl(
                                   const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer0,
                                   const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer1,
                                   const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer2,
                                   const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer3,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts0,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf0,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output0,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts0,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf0,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts1,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf1,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output1,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts1,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf1,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts2,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf2,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output2,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts2,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf2,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts3,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf3,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output3,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts3,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf3,
                                   // Per-layer weight descriptors in GLOBAL memory, [num_layers][4]:
                                   // (l1_w, l1_w_sf, l2_w, l2_w_sf); consumed via tensormap fences.
                                   const cute::TmaDescriptor* __restrict__ weight_descs,
                                   const uint32_t num_layers,
                                   const float* __restrict__ l1_alphas,
                                   const float* __restrict__ l2_alphas,
                                   const float* __restrict__ l2_act_scales) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue threads");
    DG_STATIC_ASSERT(kNumAGRanks <= kNumDispatchThreads and kNumAGRanks <= kNumEpilogueThreads,
                     "Insufficient threads to notify AG ranks");
    DG_STATIC_ASSERT(kNumExperts % kNumEGRanks == 0, "Invalid number of experts or EG ranks");
    DG_STATIC_ASSERT(1 <= kNumLanes and kNumLanes <= 4, "M2N EG supports one to four microbatch lanes");
    DG_STATIC_ASSERT(not kUseSwiGLUOAI or (kUseFP8Weights and not kUseNVFP4),
                     "SwiGLU-OAI requires MXFP8 weights and FP8 activations");
    DG_STATIC_ASSERT(not kUseSitu or not kUseNVFP4, "SiTU requires FP8 activations");
    DG_STATIC_ASSERT(not kUseSitu or kActivationClamp == cute::numeric_limits<float>::infinity(),
                     "SiTU does not support activation_clamp");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts0);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf0);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output0);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts0);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf0);
        if constexpr (kNumLanes >= 2) {
            cute::prefetch_tma_descriptor(&tensor_map_l1_acts1);
            cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf1);
            cute::prefetch_tma_descriptor(&tensor_map_l1_output1);
            cute::prefetch_tma_descriptor(&tensor_map_l2_acts1);
            cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf1);
        }
        if constexpr (kNumLanes >= 3) {
            cute::prefetch_tma_descriptor(&tensor_map_l1_acts2);
            cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf2);
            cute::prefetch_tma_descriptor(&tensor_map_l1_output2);
            cute::prefetch_tma_descriptor(&tensor_map_l2_acts2);
            cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf2);
        }
        if constexpr (kNumLanes >= 4) {
            cute::prefetch_tma_descriptor(&tensor_map_l1_acts3);
            cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf3);
            cute::prefetch_tma_descriptor(&tensor_map_l1_output3);
            cute::prefetch_tma_descriptor(&tensor_map_l2_acts3);
            cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf3);
        }
    }

    // Token and buffer layouts
    constexpr uint32_t kPacking = kUseNVFP4 ? 2 : 1;
    constexpr uint32_t kGranK = kUseNVFP4 ? 16 : 32;
    constexpr auto fp8_token_layout = layout::Data(kHidden / kPacking);
    constexpr auto bf16_token_layout = layout::Data(kHidden * sizeof(nv_bfloat16));
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden / kPacking);
    constexpr auto fp8_sf_layout = layout::Data(kHidden / kGranK);
    // Pad the allocation tail, not the M-major scale stride.
    constexpr auto fp8_intermediate_sf_layout = layout::Data(
        math::constexpr_align(kIntermediateHidden / kGranK, 16u));
    constexpr auto input_topk_idx_layout = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout = layout::Data(sizeof(float), false);

    // SF and its buffer configs
    constexpr uint32_t kSFChunkK = kGranK * 4;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // UTCCP 4x32 transpose index mapping within each 128-element group
    const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_expert) {
        const uint32_t idx = token_idx_in_expert % BLOCK_M;
        return token_idx_in_expert / BLOCK_M * SF_BLOCK_M +
               (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    // Byte-addressed tiles: NVFP4 keeps both operands packed; the FP8 path
    // uses FP8 activations and either FP8 or unpacked FP4 weights.
    using a_dtype_t = uint8_t;
    using b_dtype_t = uint8_t;
    using mma_a_fmt_t = std::conditional_t<kUseNVFP4, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;
    using mma_b_fmt_t = std::conditional_t<kUseNVFP4, cutlass::float_e2m1_t,
        std::conditional_t<kUseFP8Weights, cutlass::float_e4m3_t, cutlass::detail::float_e2m1_unpacksmem_t>>;
    using sf_fmt_t = std::conditional_t<kUseNVFP4, cutlass::float_ue4m3_t, cutlass::float_ue8m0_t>;

    // MMA configs (always swap A/B, 2-CTA MMA, K-major)
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t UMMA_K_BYTES = 32;
    constexpr uint32_t UMMA_K = UMMA_K_BYTES * kPacking;
    constexpr uint32_t BLOCK_K_BYTES = BLOCK_K / kPacking;
    constexpr uint32_t kNumMMAsPerSFChunk = kSFChunkK / UMMA_K;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K_BYTES == 128, "Invalid block K");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = BLOCK_K_BYTES * sizeof(a_dtype_t);
    constexpr uint32_t kSwizzleBMode = BLOCK_K_BYTES * sizeof(b_dtype_t);
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    constexpr uint64_t kActsCacheHint = static_cast<uint64_t>(BLOCK_M <= 128 ?
        cute::TMA::CacheHintSm100::EVICT_LAST : cute::TMA::CacheHintSm100::EVICT_NORMAL);

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;
    using task_info_t = sched::TaskInfo<false>;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t L1_OUT_BLOCK_N_BYTES = L1_OUT_BLOCK_N / kPacking;
    // Only activation pulls shrink; the full dispatch warpgroup still synchronizes and cleans up.
    DG_STATIC_ASSERT(kNumPullWarps > 0 and kNumPullWarps <= kNumDispatchWarps, "Invalid number of pull warps");
    DG_STATIC_ASSERT(not kUseNVFP4 or kNumPullWarps == kNumDispatchWarps, "NVFP4 requires all dispatch warps");
    constexpr uint32_t kNumDispatchBarrierSlots = kNumPullWarps * kNumDispatchPullStages;
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchBarrierSlots, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K_BYTES * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K_BYTES * sizeof(b_dtype_t);
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = SF_BLOCK_M * sizeof(uint32_t) * (BLOCK_K / kSFChunkK);
    constexpr uint32_t SMEM_SFB_SIZE_PER_STAGE = SF_BLOCK_N * sizeof(uint32_t) * (BLOCK_K / kSFChunkK);
    constexpr uint32_t SMEM_CD_L1_SIZE =
        kNumEpilogueWarpgroups * STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES * sizeof(cutlass::float_e4m3_t) * kNumTMAStoreStages;
    constexpr uint32_t SMEM_CD_L2_SIZE =
        kNumEpilogueWarpgroups * STORE_BLOCK_M * BLOCK_N * sizeof(nv_bfloat16);
    constexpr uint32_t SMEM_CD_SIZE = SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
    constexpr uint32_t SMEM_CD_L1_SIZE_PER_STAGE = SMEM_CD_L1_SIZE / kNumTMAStoreStages;
    DG_STATIC_ASSERT(SMEM_CD_SIZE % kSharedMemoryAlignment == 0 and
                     SMEM_A_SIZE_PER_STAGE % kSharedMemoryAlignment == 0 and
                     SMEM_B_SIZE_PER_STAGE % kSharedMemoryAlignment == 0,
                     "Shared memory of CD/A/B must be aligned to 1024 bytes");

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // Assign shared memory for dispatch warps
    const auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumPullWarps, kNumDispatchPullStages,
        math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));

    // GEMM shared memory: C/D, A, B
    auto smem_gemm_base = math::advance_ptr(
        smem_buffer, SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE);

    auto smem_cd = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<uint8_t>(smem_gemm_base, i * SMEM_CD_L1_SIZE_PER_STAGE);
    });
    auto smem_cd_l2 = smem_cd[0];
    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<b_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });

    auto sf_start_ptr = math::advance_ptr<uint8_t>(smem_gemm_base,
        SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<uint32_t*>(sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfb = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<uint32_t*>(sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + i * SMEM_SFB_SIZE_PER_STAGE);
    });

    auto smem_amax_reduction = reinterpret_cast<float2*>(smem_sfb[kNumStages]);

    // Task payloads, barriers and tensor memory pointer
    auto task_infos = reinterpret_cast<task_info_t*>(smem_amax_reduction + STORE_BLOCK_M * kNumEpilogueWarps / 2);
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(task_infos + kNumScheduleStages);
    auto dispatch_barriers      = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (i); });
    auto full_barriers          = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarrierSlots + i); });
    auto empty_barriers         = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarrierSlots + kNumStages + i); });
    auto tmem_full_barriers     = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarrierSlots + kNumStages * 2 + i); });
    auto tmem_empty_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarrierSlots + kNumStages * 2 + kNumEpilogueStages + i); });
    auto task_info_full_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarrierSlots + kNumStages * 2 + kNumEpilogueStages * 2 + i); });
    auto task_info_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarrierSlots + kNumStages * 2 + kNumEpilogueStages * 2 + kNumScheduleStages + i); });
    auto tmem_ptr_in_smem       = reinterpret_cast<uint32_t*>(task_info_empty_barriers[kNumScheduleStages]);

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 1) {
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchBarrierSlots; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                full_barriers[i]->init(2 * 2);
                empty_barriers[i]->init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                tmem_full_barriers[i]->init(1);
                tmem_empty_barriers[i]->init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                task_info_full_barriers[i]->init(1);
                task_info_empty_barriers[i]->init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        Allocator().allocate(kNumTmemCols, tmem_ptr_in_smem);
    }
    comm::cluster_sync_with_relaxed_arrive();

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Cross-lane persistent phase counters (the mbarrier/TMEM phases carry
    // across the lane loop; resetting them would deadlock the pipelines)
    uint32_t pull_mbarrier_phase[kNumDispatchPullStages] = {};
    uint32_t mma_iter_idx = 0, epi_iter_idx = 0;
    uint32_t sched_stage_idx = 0, sched_phase = 0;

    // ---- layer loop: ONE launch serves the whole step ---------------------
    // Per-launch costs (smem barrier init, cluster syncs, TMEM alloc,
    // launch ramp) amortize across all layers; the per-layer weight
    // descriptors live in global memory behind tensormap fences.
    for (uint32_t layer_i = 0; layer_i < num_layers; ++ layer_i) {
    const cute::TmaDescriptor* tensor_map_l1_weights = weight_descs + layer_i * 4 + 0;
    const cute::TmaDescriptor* tensor_map_l1_weights_sf = weight_descs + layer_i * 4 + 1;
    const cute::TmaDescriptor* tensor_map_l2_weights = weight_descs + layer_i * 4 + 2;
    const cute::TmaDescriptor* tensor_map_l2_weights_sf = weight_descs + layer_i * 4 + 3;

    // ---- microbatch-lane loop: one full-width pass per lane ----------------
    for (uint32_t lane_i = 0; lane_i < kNumLanes; ++ lane_i) {
    const auto& sym_buffer = lane_i == 0 ? sym_buffer0 :
                             (lane_i == 1 ? sym_buffer1 :
                             (lane_i == 2 ? sym_buffer2 : sym_buffer3));
    const auto& tensor_map_l1_acts = lane_i == 0 ? tensor_map_l1_acts0 :
                                     (lane_i == 1 ? tensor_map_l1_acts1 :
                                     (lane_i == 2 ? tensor_map_l1_acts2 : tensor_map_l1_acts3));
    const auto& tensor_map_l1_acts_sf = lane_i == 0 ? tensor_map_l1_acts_sf0 :
                                        (lane_i == 1 ? tensor_map_l1_acts_sf1 :
                                        (lane_i == 2 ? tensor_map_l1_acts_sf2 : tensor_map_l1_acts_sf3));
    const auto& tensor_map_l1_output = lane_i == 0 ? tensor_map_l1_output0 :
                                       (lane_i == 1 ? tensor_map_l1_output1 :
                                       (lane_i == 2 ? tensor_map_l1_output2 : tensor_map_l1_output3));
    const auto& tensor_map_l2_acts = lane_i == 0 ? tensor_map_l2_acts0 :
                                     (lane_i == 1 ? tensor_map_l2_acts1 :
                                     (lane_i == 2 ? tensor_map_l2_acts2 : tensor_map_l2_acts3));
    const auto& tensor_map_l2_acts_sf = lane_i == 0 ? tensor_map_l2_acts_sf0 :
                                        (lane_i == 1 ? tensor_map_l2_acts_sf1 :
                                        (lane_i == 2 ? tensor_map_l2_acts_sf2 : tensor_map_l2_acts_sf3));
    // Workspaces (must match the AG kernel byte-for-byte)
    const auto workspace = layout::WorkspaceM2N(
        sym_buffer.get_base_ptr(), kNumAGRanks, kNumEGRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk);

    // Registered inputs (live on AG ranks; EG pulls through `sym_buffer.map`)
    const auto input_token_buffer = layout::Buffer(
        fp8_token_layout, 1, kNumMaxTokensPerRank, workspace.get_end_ptr());
    const auto input_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, kNumMaxTokensPerRank, input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer = layout::Buffer(
        input_topk_idx_layout, 1, kNumMaxTokensPerRank, input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(
        input_topk_weights_layout, 1, kNumMaxTokensPerRank, input_topk_idx_buffer.get_end_ptr());

    // L1 inputs
    const auto l1_token_buffer = layout::Buffer(
        fp8_token_layout, 1, kNumMaxPoolTokens, input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, kNumPaddedSFPoolTokens, l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(
        l1_topk_weights_layout, 1, kNumMaxPoolTokens, l1_sf_buffer.get_end_ptr());

    // L2 inputs
    const auto l2_token_buffer = layout::Buffer(
        fp8_intermediate_token_layout, 1, kNumMaxPoolTokens, l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer = layout::Buffer(
        fp8_intermediate_sf_layout, 1, kNumPaddedSFPoolTokens, l2_token_buffer.get_end_ptr());

    // Combine outputs (live on AG ranks; EG pushes through `sym_buffer.map`)
    const auto combine_token_buffer = layout::Buffer(
        bf16_token_layout, kNumTopk, kNumMaxTokensPerRank, l2_sf_buffer.get_end_ptr());

    // Task scheduler: experts of this EG rank; sources are the AG ranks
    auto scheduler = sched::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumAGRanks,
        kNumMaxPoolTokens / BLOCK_M,
        /* kNumSharedExperts = */ 0,
        math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
        L1_SHAPE_N / BLOCK_N,
        L2_SHAPE_N / BLOCK_N,
        L1_SHAPE_N / (BLOCK_N * 2),
        L2_SHAPE_N / (BLOCK_N * 2),
        layout::WorkspaceM2N>(
            workspace, task_info_full_barriers[0], task_info_empty_barriers[0], task_infos);
    scheduler.sched_stage_idx = sched_stage_idx;
    scheduler.sched_phase = sched_phase;

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
    // Publishes the current round's local count sums from the dispatch warps
    // to the GEMM and scheduler warps.
    constexpr uint32_t kSchedFetchBarrierIdx = 8;
    constexpr uint32_t kNumSchedFetchThreads = kNumDispatchThreads + 4 * 32;

    using namespace m2n_detail;

    // Adjust registers
    constexpr uint32_t kNumDispatchRegisters = 128;
    constexpr uint32_t kNumNonEpilogueRegisters = 128;
    constexpr uint32_t kNumEpilogueRegisters = 240;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
                     "Too many registers");

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // The previous cleanup clears ready before returning its credits.
        // AGs consume those credits before publishing the next round.
        // One warp per CTA acquires all source publications and sums counts
        // in parallel over experts. Reuse the existing CTA scheduler barrier
        // so the pull and scheduler warps read the same shared counts.
        if (warp_idx == 0) {
            for (uint32_t src = lane_idx; src < kNumAGRanks; src += 32) {
                const auto ready = workspace.get_dispatch_ready_ptr(src);
                comm::wait_until(
                    [=]() { return ptx::ld_acq_sys(ready) == 1; },
                    [=]() { printf("M2N dispatch timeout: EG rank=%u AG rank=%u\n", sym_buffer.rank_idx, src); });
            }
            __syncwarp();
            #pragma unroll
            for (uint32_t expert = lane_idx; expert < kNumExpertsPerRank; expert += 32) {
                uint32_t count = 0;
                #pragma unroll
                for (uint32_t src = 0; src < kNumAGRanks; ++ src)
                    count += static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(src, expert));
                ptx::st_shared(smem_expert_count + expert, count);
            }
        }
        asm volatile("" ::: "memory");
        ptx::sync_unaligned(kNumSchedFetchThreads, kSchedFetchBarrierIdx);
        asm volatile("" ::: "memory");

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Carry the acquired AG publication into the asynchronous TMA loads.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        scheduler.template fetch_expert_recv_count<true>(smem_expert_count);

        uint32_t expert_pool_block_offset = 0;

        // Per-source-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumAGRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumPullWarps;

        struct PullTokenRecord {
            bool valid;
            uint32_t rank_idx;
            uint32_t src_token_topk_idx;
            uint32_t src_token_idx;
            uint32_t src_topk_idx;
            uint32_t token_idx_in_expert;
            uint32_t pool_token_idx;
            uint32_t sf_pool_token_idx;
            uint32_t pool_block_idx;
        };

        auto prepare_pull_token = [&](const uint32_t& token_idx, PullTokenRecord& record) {
            record.valid = false;

            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++ current_expert_idx >= kNumExpertsPerRank)
                    return;

                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }

            // Load per-source-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    stored_rank_count[i] = j < kNumAGRanks ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
            }

            // Round-robin source rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Read source token-topk index (written by the AG dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            record.valid = true;
            record.rank_idx = current_rank_in_expert_idx;
            record.src_token_topk_idx = src_token_topk_idx;
            record.src_token_idx = src_token_idx;
            record.src_topk_idx = src_topk_idx;
            record.token_idx_in_expert = token_idx_in_expert;
            record.pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            record.sf_pool_token_idx = expert_pool_block_offset * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_expert);
            record.pool_block_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;
        };

        auto issue_pull_token = [&](const PullTokenRecord& record, const uint32_t& pull_stage_idx) {
            const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(pull_stage_idx);
            const auto pull_mbarrier = dispatch_barriers[warp_idx * kNumDispatchPullStages + pull_stage_idx];

            if (record.valid and cute::elect_one_sync()) {
                ptx::tma_load_1d(
                    pull_buffer.get_base_ptr(),
                    sym_buffer.map(input_token_buffer.get_data_buffer(record.src_token_idx).get_base_ptr(),
                                   record.rank_idx),
                    pull_mbarrier, kHidden / kPacking);
                ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden / kPacking);
            }
            __syncwarp();
        };

        auto finish_pull_token = [&](const PullTokenRecord& record, const uint32_t& pull_stage_idx) {
            const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(pull_stage_idx);
            const auto pull_mbarrier = dispatch_barriers[warp_idx * kNumDispatchPullStages + pull_stage_idx];

            // Overlap the remote top-k weight read with the scale-factor copy.
            const auto weight = *sym_buffer.map(
                input_topk_weights_buffer.get_base_ptr<float>() + record.src_token_topk_idx,
                record.rank_idx);

            // Load and store SF (overlaps with TMA token load)
            constexpr uint32_t kNumSFUint32 = kHidden / (kGranK * 4);
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                input_sf_buffer.get_data_buffer(record.src_token_idx).get_base_ptr<uint32_t>(),
                record.rank_idx);
            const auto local_sf_ptr = l1_sf_buffer.get_base_ptr<uint32_t>();
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    local_sf_ptr[j * kNumPaddedSFPoolTokens + record.sf_pool_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();

            // Store weights and token data
            if (cute::elect_one_sync()) {
                *l1_topk_weights_buffer.get_data_buffer(record.pool_token_idx).get_base_ptr<float>() = weight;

                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase[pull_stage_idx]);

                ptx::tma_store_1d(
                    l1_token_buffer.get_data_buffer(record.pool_token_idx).get_base_ptr(),
                    pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());

                // Write source metadata for combine write-back (AG union rank)
                *workspace.get_token_src_metadata_ptr(record.pool_token_idx) =
                    {record.rank_idx, record.src_token_idx, record.src_topk_idx};

                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
                ptx::red_add_rel(workspace.get_l1_arrival_count_ptr(record.pool_block_idx), 1);
            }
            __syncwarp();
        };

        if (warp_idx < kNumPullWarps) {
            PullTokenRecord current_record = {};
            PullTokenRecord next_record = {};
            uint32_t current_pull_stage = 0;
            uint32_t next_token_idx = sm_idx * kNumPullWarps + warp_idx;
            prepare_pull_token(next_token_idx, current_record);
            next_token_idx += kNumGlobalWarps;
            issue_pull_token(current_record, current_pull_stage);

            if constexpr (kNumDispatchPullStages == 1) {
                while (current_record.valid) {
                    finish_pull_token(current_record, current_pull_stage);
                    prepare_pull_token(next_token_idx, next_record);
                    next_token_idx += kNumGlobalWarps;
                    issue_pull_token(next_record, current_pull_stage);
                    current_record = next_record;
                }
            } else {
                while (current_record.valid) {
                    const uint32_t next_pull_stage =
                        current_pull_stage + 1 == kNumDispatchPullStages ? 0 : current_pull_stage + 1;
                    prepare_pull_token(next_token_idx, next_record);
                    next_token_idx += kNumGlobalWarps;
                    issue_pull_token(next_record, next_pull_stage);
                    finish_pull_token(current_record, current_pull_stage);
                    current_record = next_record;
                    current_pull_stage = next_pull_stage;
                }
            }
        }

        // Clean workspace for the next usage
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            if (thread_idx == 0) {
                *workspace.get_l1_task_count_ptr() = 0;
                *workspace.get_l2_task_count_ptr() = 0;
            }
            // The cleanup signal below precedes the next AG publication.
            for (uint32_t src = thread_idx; src < kNumAGRanks; src += kNumDispatchThreads)
                *workspace.get_dispatch_ready_ptr(src) = 0;
        } else {
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const auto num_recv_tokens = scheduler.get_num_tokens(i);
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Clean L1 and L2 arrival stuffs
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_arrival_count_ptr(expert_pool_block_offset + j) = 0;
                    *workspace.get_l2_arrival_mask_ptr(expert_pool_block_offset + j) = 0;
                }
                __syncwarp();
            }
        }

        // Return input-slot credits only after all CTAs finished cleanup,
        // including clearing this round's dispatch-ready flags.
        asm volatile("" ::: "memory");
        comm::m2n_notify_ag<kNumAGRanks, kNumRanks, kNumSMs, kDispatchGridSyncIndex>(
            workspace, sym_buffer, workspace.get_eg_credit_ptr(), sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
        );
    } else if (warp_idx == kNumDispatchWarps) {
        // Wait until dispatch warps have reached the scheduler-fetch point.
        ptx::sync_unaligned(kNumSchedFetchThreads, kSchedFetchBarrierIdx);

        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto block_phase = task_info.block_phase;
            const auto num_k_blocks = task_info.shape_k / BLOCK_K;
            const auto tensor_map_a_ptr = block_phase == sched::BlockPhase::Linear2
                ? &tensor_map_l2_acts : &tensor_map_l1_acts;
            const auto tensor_map_sfa_ptr = block_phase == sched::BlockPhase::Linear2
                ? &tensor_map_l2_acts_sf : &tensor_map_l1_acts_sf;

            const uint32_t pool_block_idx = task_info.pool_block_idx;

            // Wait the entire token arrival for linear 1
            if (block_phase == sched::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_arrival_count_ptr(pool_block_idx);
                const auto expected = task_info.valid_m;
                while (ptx::ld_acq(ptr) != expected);
            }

            // The full pool starts from a cleared mask on every layer/lane.
            sched::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K> l2_k_block_dependency(
                workspace.get_l2_arrival_mask_ptr(pool_block_idx), 0);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (block_phase == sched::BlockPhase::Linear2)
                    l2_k_block_dependency.wait(k_block_idx);
                empty_barriers[stage_idx]->wait(phase ^ 1);

                uint32_t m_idx = pool_block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K_BYTES;
                uint32_t sfa_m_idx = pool_block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / kSFChunkK);

                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        tensor_map_a_ptr, full_barriers[stage_idx], smem_a[stage_idx], k_idx, m_idx, 2, 0, kActsCacheHint);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    if (is_leader_cta) {
                        full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE * 2 + SMEM_SFA_SIZE_PER_STAGE * 2);
                    } else {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Wait until dispatch warps have reached the scheduler-fetch point.
        ptx::sync_unaligned(kNumSchedFetchThreads, kSchedFetchBarrierIdx);

        // The weight descriptors live in gmem: acquire the tensormap proxy
        // before the first TMA issue of this layer (cheap, per-thread)
        if (cute::elect_one_sync()) {
            cute::tma_descriptor_fence_acquire(tensor_map_l1_weights);
            cute::tma_descriptor_fence_acquire(tensor_map_l1_weights_sf);
            cute::tma_descriptor_fence_acquire(tensor_map_l2_weights);
            cute::tma_descriptor_fence_acquire(tensor_map_l2_weights_sf);
        }
        __syncwarp();
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto block_phase = task_info.block_phase;
            const auto local_expert_idx = task_info.local_expert_idx;
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = task_info.shape_k / BLOCK_K;
            const auto tensor_map_b_ptr =
                block_phase == sched::BlockPhase::Linear2 ? tensor_map_l2_weights : tensor_map_l1_weights;
            const auto tensor_map_sfb_ptr =
                block_phase == sched::BlockPhase::Linear2 ? tensor_map_l2_weights_sf : tensor_map_l1_weights_sf;

            const auto shape_n = task_info.shape_n;
            const auto shape_k = task_info.shape_k;
            const auto shape_sfb_k = math::ceil_div(shape_k, kGranK * 4u);

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);

                uint32_t n_idx = local_expert_idx * shape_n + n_block_idx * BLOCK_N;
                uint32_t k_idx = k_block_idx * BLOCK_K_BYTES;
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = local_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / kSFChunkK);

                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                        tensor_map_b_ptr, full_barriers[stage_idx], smem_b[stage_idx], k_idx, n_idx, 2);
                    tma::copy<BLOCK_N, 1, 0>(
                        tensor_map_sfb_ptr, full_barriers[stage_idx], smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                    if (is_leader_cta) {
                        // Each CTA issues the 2SM weight load; the transaction
                        // counts GMEM bytes, so packed FP4 credits half the
                        // unpacked smem bytes per issue while FP8 credits full.
                        constexpr uint32_t kBArrivalBytes =
                            (kUseNVFP4 or kUseFP8Weights) ? SMEM_B_SIZE_PER_STAGE * 2 : SMEM_B_SIZE_PER_STAGE;
                        full_barriers[stage_idx]->arrive_and_expect_tx(kBArrivalBytes + SMEM_SFB_SIZE_PER_STAGE * 2);
                    } else {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Wait until dispatch warps have reached the scheduler-fetch point.
        ptx::sync_unaligned(kNumSchedFetchThreads, kSchedFetchBarrierIdx);

        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                mma_b_fmt_t, mma_a_fmt_t, float, sf_fmt_t,
                UMMA_M, UMMA_N,
                cute::UMMA::Major::K, cute::UMMA::Major::K
            >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, BLOCK_K_BYTES, kSwizzleAMode>(smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, BLOCK_K_BYTES, kSwizzleBMode>(smem_b[0], 0, 0);
            uint32_t a_desc_lo = lane_idx < kNumStages ? a_desc.lo + lane_idx * SMEM_A_SIZE_PER_STAGE / 16 : 0u;
            uint32_t b_desc_lo = lane_idx < kNumStages ? b_desc.lo + lane_idx * SMEM_B_SIZE_PER_STAGE / 16 : 0u;

            DG_STATIC_ASSERT((UMMA_M == 64  and UMMA_N %  8 == 0 and  8 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                             "Invalid MMA instruction shape");

            auto& current_iter_idx = mma_iter_idx;
            task_info_t task_info;
            while (scheduler.get_next_task(task_info)) {
                const auto num_k_blocks = task_info.shape_k / BLOCK_K;
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                tmem_empty_barriers[accum_stage_idx]->wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(empty_barriers[stage_idx]));
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    ptx::tcgen05_after_thread_sync();

                    const auto a_desc_base_lo = ptx::exchange(a_desc_lo, stage_idx);
                    const auto b_desc_base_lo = ptx::exchange(b_desc_lo, stage_idx);
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t sf_chunk_idx = 0; sf_chunk_idx < BLOCK_K / kSFChunkK; ++ sf_chunk_idx) {
                            // UTCCP copy SFA and SFB to TMEM
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = smem_sfa[stage_idx] + sf_chunk_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = smem_sfb[stage_idx] + sf_chunk_idx * SF_BLOCK_N + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }

                            #pragma unroll
                            for (uint32_t k = 0; k < kNumMMAsPerSFChunk; ++ k) {
                                const uint32_t mma_idx = sf_chunk_idx * kNumMMAsPerSFChunk + k;
                                const auto runtime_instr_desc =
                                    mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k, k);
                                a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, 0, mma_idx * UMMA_K_BYTES);
                                b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(b_desc_base_lo, 0, mma_idx * UMMA_K_BYTES);
                                if constexpr (kUseNVFP4) {
                                    ptx::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                                        b_desc, a_desc, accum_stage_idx * UMMA_N,
                                        k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                        kTmemStartColOfSFB, kTmemStartColOfSFA);
                                } else {
                                    ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                        b_desc, a_desc, accum_stage_idx * UMMA_N,
                                        k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                        kTmemStartColOfSFB, kTmemStartColOfSFA);
                                }
                            }
                        }
                    }
                    __syncwarp();

                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages]->wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        ptx::sync_unaligned(kNumSchedFetchThreads, kSchedFetchBarrierIdx);
        asm volatile("" ::: "memory");

        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if (is_leader_cta)
            scheduler.template mainloop<true>(0, smem_expert_count);

    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        auto& current_iter_idx = epi_iter_idx;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            tmem_full_barriers[accum_stage_idx]->wait(accum_phase);
            ptx::tcgen05_after_thread_sync();
            scheduler.release_task_info();

            const auto block_phase = task_info.block_phase;
            const auto local_expert_idx = task_info.local_expert_idx;
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            uint32_t m_idx = pool_block_idx * BLOCK_M;
            uint32_t n_idx = n_block_idx * BLOCK_N;

            if (block_phase == sched::BlockPhase::Linear1) {
                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
                //   (values[0], values[2]), (values[1], values[3]),
                //   (values[4], values[6]), (values[5], values[7])
                float stored_cached_weight = 0;
                float2 l1_alpha = {1.0f, 1.0f};
                float l2_act_scale = 1.0f;
                if constexpr (kUseNVFP4) {
                    const uint32_t expert_offset = layer_i * kNumExpertsPerRank + local_expert_idx;
                    l1_alpha = __ldg(reinterpret_cast<const float2*>(l1_alphas) + expert_offset);
                    l2_act_scale = __ldg(l2_act_scales + expert_offset);
                }

                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        break;
                    }

                    float2 swiglu_values[kNumAtomsPerStore * 2];
                    float2 amax_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        float2 weights = {l2_act_scale, l2_act_scale};
                        if constexpr (not kUseNVFP4) {
                            if ((j * ATOM_M) % 32 == 0 and (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                                stored_cached_weight = *l1_topk_weights_buffer
                                    .get_data_buffer(m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx)
                                    .get_base_ptr<float>();
                            }
                            weights = {
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                            };
                        }

                        // Load from TMEM
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        if (j == WG_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        }

                        // Preserve FP32 -> BF16 -> FP32 rounding before activation.
                        // Gate/up pairs: (0, 2), (1, 3), (4, 6), (5, 7)
                        auto fp32_values = reinterpret_cast<float*>(values);
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            if constexpr (kUseNVFP4) {
                                fp32_values[k * 4 + 0] *= l1_alpha.x;
                                fp32_values[k * 4 + 1] *= l1_alpha.x;
                                fp32_values[k * 4 + 2] *= l1_alpha.y;
                                fp32_values[k * 4 + 3] *= l1_alpha.y;
                            }
                            auto bf16_gate = __float22bfloat162_rn(make_float2(fp32_values[k * 4], fp32_values[k * 4 + 1]));
                            auto bf16_up = __float22bfloat162_rn(make_float2(fp32_values[k * 4 + 2], fp32_values[k * 4 + 3]));

                            if constexpr (not kUseSitu and kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                                bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                            }

                            auto gate = __bfloat1622float2(bf16_gate);
                            constexpr float kSwiGLUAlpha = 1.702f;
                            const auto sigmoid_in = kUseSwiGLUOAI ?
                                __fmul2_rn(gate, {kSwiGLUAlpha, kSwiGLUAlpha}) : gate;
                            auto neg_gate_exp = make_float2(
                                kFastMath ? __expf(-sigmoid_in.x) : expf(-sigmoid_in.x),
                                kFastMath ? __expf(-sigmoid_in.y) : expf(-sigmoid_in.y));
                            const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                            auto up = __bfloat1622float2(bf16_up);
                            if constexpr (kUseSwiGLUOAI) {
                                const float2 sig = kFastMath ?
                                    make_float2(math::fast_rcp(denom.x), math::fast_rcp(denom.y)) :
                                    make_float2(1.0f / denom.x, 1.0f / denom.y);
                                gate = __fmul2_rn(gate, sig);
                                up = __fadd2_rn(up, {1.0f, 1.0f});
                            } else if constexpr (kUseSitu) {
                                constexpr float kSituBeta = 4.0f;
                                constexpr float kSituLinearBeta = 25.0f;
                                const float2 sig = kFastMath ?
                                    make_float2(math::fast_rcp(denom.x), math::fast_rcp(denom.y)) :
                                    make_float2(1.0f / denom.x, 1.0f / denom.y);
                                gate = {kSituBeta * tanhf(gate.x / kSituBeta) * sig.x,
                                        kSituBeta * tanhf(gate.y / kSituBeta) * sig.y};
                                up = {kSituLinearBeta * tanhf(up.x / kSituLinearBeta),
                                      kSituLinearBeta * tanhf(up.y / kSituLinearBeta)};
                            } else if constexpr (kFastMath) {
                                gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                            } else {
                                gate = {gate.x / denom.x, gate.y / denom.y};
                            }
                            auto activated = __fmul2_rn(gate, up);
                            if constexpr (kUseNVFP4) {
                                // CuTeDSL quantizes the BF16 SiLU output before applying routing weights.
                                activated = __bfloat1622float2(__float22bfloat162_rn(activated));
                            }
                            // FP8 route weights precede quantization; NVFP4 routing is applied by AG.
                            swiglu_values[i * 2 + k] = __fmul2_rn(activated, weights);
                        }

                        amax_values[i].x = math::warp_reduce<4, true>(
                            cute::max(cute::abs(swiglu_values[i * 2 + 0].x), cute::abs(swiglu_values[i * 2 + 1].x)),
                            math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            cute::max(cute::abs(swiglu_values[i * 2 + 0].y), cute::abs(swiglu_values[i * 2 + 1].y)),
                            math::ReduceMax<float>());
                        if (not kUseNVFP4 and lane_idx < 4)
                            smem_amax_reduction[epilogue_warp_idx * (STORE_BLOCK_M / 2) + i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                        __syncwarp();
                    }

                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        float2 sf, sf_inv;
                        uint2 sf_bits;
                        if constexpr (kUseNVFP4) {
                            math::get_nvfp4_sf_and_sf_inv(amax_values[i], sf, sf_inv, sf_bits);
                        } else {
                            const float2 wp_amax =
                                smem_amax_reduction[(epilogue_warp_idx ^ 1) * (STORE_BLOCK_M / 2) + i * (ATOM_M / 2) + lane_idx % 4];
                            amax_values[i].x = cute::max(amax_values[i].x, wp_amax.x);
                            amax_values[i].y = cute::max(amax_values[i].y, wp_amax.y);
                            math::get_e4m3_sf_and_sf_inv(amax_values[i], sf, sf_inv);
                            sf_bits = {*reinterpret_cast<const uint32_t*>(&sf.x) >> 23,
                                       *reinterpret_cast<const uint32_t*>(&sf.y) >> 23};
                        }

                        const float2 upper = __fmul2_rn(swiglu_values[i * 2 + 0], sf_inv);
                        const float2 lower = __fmul2_rn(swiglu_values[i * 2 + 1], sf_inv);
                        const auto smem_base = smem_cd[tma_stage_idx]
                            + epilogue_wg_idx * STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES
                            + i * ATOM_M * L1_OUT_BLOCK_N_BYTES;
                        if constexpr (kUseNVFP4) {
                            const uint32_t packed = math::cast_into_e2m1x2_pairs(upper, lower);
                            const uint32_t byte_in_row = warp_idx_in_wg * (L1_OUT_BLOCK_N_BYTES / 4) + lane_idx / 4;
                            #pragma unroll
                            for (uint32_t t = 0; t < 2; ++ t) {
                                const uint32_t row = (lane_idx % 4) * 2 + t;
                                const uint32_t swizzled_byte =
                                    ((byte_in_row / kNumBankGroupBytes) ^ ((row / 4) & 1)) * kNumBankGroupBytes
                                    + byte_in_row % kNumBankGroupBytes;
                                smem_base[row * L1_OUT_BLOCK_N_BYTES + swizzled_byte] =
                                    static_cast<uint8_t>(packed >> (t * 8));
                            }
                        } else {
                            const auto fp8x4_values = __nv_fp8x4_e4m3(make_float4(upper.x, upper.y, lower.x, lower.y));
                            const uint32_t row = lane_idx;
                            const uint32_t col = warp_idx_in_wg;
                            const auto smem_ptr = smem_base + row * L1_OUT_BLOCK_N_BYTES
                                + (col ^ (row / 2)) * kNumBankGroupBytes;
                            ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);
                        }

                        if ((kUseNVFP4 or warp_idx_in_wg % 2 == 0) and lane_idx < 4) {
                            const uint32_t k_idx = kUseNVFP4
                                ? n_block_idx * 4 + warp_idx_in_wg
                                : n_block_idx * 2 + warp_idx_in_wg / 2;
                            const uint32_t k_uint_idx = k_idx / 4, byte_idx = k_idx % 4;
                            const uint32_t mn_stride = kNumPaddedSFPoolTokens * sizeof(uint32_t);
                            const auto sf_base_ptr = l2_sf_buffer.get_base_ptr<uint8_t>();
                            const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            const auto sf_pool_token_idx = pool_block_idx * SF_BLOCK_M
                                + transform_sf_token_idx(token_base_idx) + (lane_idx * 2) * 4;
                            const auto sf_addr = k_uint_idx * mn_stride + sf_pool_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
                            sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_bits.x);
                            sf_base_ptr[sf_addr + 4 * static_cast<uint32_t>(sizeof(uint32_t))] =
                                static_cast<uint8_t>(sf_bits.y);
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N_BYTES;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output,
                            smem_cd[tma_stage_idx] + epilogue_wg_idx * STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES,
                            out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    DG_STATIC_ASSERT(L2_SHAPE_K <= 64 * L1_OUT_BLOCK_N, "L2 shape K is too large");
                    ptx::red_or_rel_gpu(
                        workspace.get_l2_arrival_mask_ptr(pool_block_idx),
                        1ull << n_block_idx
                    );
                }
                __syncwarp();
            } else {
                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

                // L2 BF16 epilogue: write GEMM output to the source AG rank's
                // combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        break;
                    }

                    // Overlap source metadata reads with TMEM loads and the shared-memory transpose.
                    layout::TokenSrcMetadata cached_src_metadata[kNumRowsPerWarp];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            cached_src_metadata[j] = *workspace.get_token_src_metadata_ptr(m_idx + m_idx_in_block);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++ i) {
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        }

                        if constexpr (kUseNVFP4) {
                            const float alpha = __ldg(l2_alphas + layer_i * kNumExpertsPerRank + local_expert_idx);
                            auto fp32_values = reinterpret_cast<float*>(values);
                            #pragma unroll
                            for (uint32_t v = 0; v < ATOM_M; ++ v)
                                fp32_values[v] *= alpha;
                        }

                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = smem_cd_l2 +
                            epilogue_wg_idx * STORE_BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr
                        );
                    }

                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        if (m_idx_in_block >= valid_m)
                            break;

                        const auto& src_metadata = cached_src_metadata[j];
                        const uint32_t dst_rank_idx = src_metadata.rank_idx;
                        const uint32_t dst_token_idx = src_metadata.token_idx;
                        const uint32_t dst_topk_idx = src_metadata.topk_idx;

                        const auto smem_ptr = smem_cd_l2 +
                            epilogue_wg_idx * STORE_BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }
        // Unlike a one-layer kernel, the next lane reuses these schedule slots.
        // Other consumers reach the next fetch barrier before publication resumes.
        scheduler.release_task_info();

        // Deallocate tensor memory (only at the very END: last layer, last lane)
        if (layer_i == num_layers - 1 and lane_i == kNumLanes - 1 and epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Publish only this EG's readiness after all local combine writes.
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );
        if (sm_idx == 0 and epilogue_thread_idx < kNumAGRanks)
            ptx::st_rel_sys(sym_buffer.map(
                workspace.get_eg_ready_ptr(sym_buffer.rank_idx - kNumAGRanks), epilogue_thread_idx), 1);

        // Barrier with dispatch warps, so that they can clean the workspace.
        // No local combine reduction on EG ranks.
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
    }
    sched_stage_idx = scheduler.sched_stage_idx;
    sched_phase = scheduler.sched_phase;
    }  // lane loop
    }  // layer loop
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm
