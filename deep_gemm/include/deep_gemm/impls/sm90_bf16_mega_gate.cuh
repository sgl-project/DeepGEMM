#pragma once

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <deep_gemm/common/math.cuh>
#include <cuda_runtime.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/epilogue/mega_gate.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/impls/sm90_mega_gate_prefill_scoring.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/mega_gate.cuh>

namespace deep_gemm {

namespace sm90_mega_gate_trace {

// Wire format shared with scripts/bench_sm90_megagate.py. Each track has one writer.
constexpr uint32_t kSlots = 512;
enum Event : uint32_t {
    EmptyWaitBegin = 1, EmptyWaitEnd,
    TMAIssueBegin, TMAIssueEnd,
    FullWaitBegin, FullWaitEnd,
    WGMMAIssueBegin, WGMMAIssueEnd,
    WGMMAWaitBegin, WGMMAWaitEnd,
    DrainBegin, DrainEnd,
    ScratchBegin, ScratchEnd,
    PublishBegin, PublishEnd,
    RouteBegin, RouteEnd,
    RouteWinner,
};

template <bool kTrace, uint32_t kTracks>
struct Track {
    uint64_t* records = nullptr;
    uint32_t count = 0;

    CUTLASS_DEVICE Track(uint64_t* buffer, const int trace_cta, const uint32_t track, const bool writer) {
        if constexpr (kTrace) {
            if (writer and (trace_cta < 0 or static_cast<uint32_t>(trace_cta) == blockIdx.x)) {
                const uint64_t cta = trace_cta < 0 ? blockIdx.x : 0;
                records = buffer + (cta * kTracks + track) * (kSlots + 1) * 2;
            }
        }
    }

    CUTLASS_DEVICE void record(const Event event, const uint32_t aux = 0) {
        if constexpr (kTrace) {
            if (records != nullptr and ++count <= kSlots) {
                uint64_t timer;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timer) :: "memory");
                records[count * 2] = (static_cast<uint64_t>(event) << 56) | aux;
                records[count * 2 + 1] = timer;
            }
        }
    }

    CUTLASS_DEVICE void finish() const {
        if constexpr (kTrace) {
            if (records != nullptr)
                records[0] = count;
        }
    }
};

} // namespace sm90_mega_gate_trace

namespace sm90_mega_gate_detail {

// Publish the local MMA warpgroup's stores to this CTA's router warps.
CUTLASS_DEVICE void arrive_routing_barrier(uint64_t* barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const auto addr = cute::cast_smem_ptr_to_uint(barrier);
    asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0];"
                 :: "r"(addr) : "memory");
#endif
}

CUTLASS_DEVICE void wait_routing_barrier(uint64_t* barrier, const uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const auto addr = cute::cast_smem_ptr_to_uint(barrier);
    asm volatile("{ .reg .pred done;\n"
                 "wait_routing: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_routing; }"
                 :: "r"(addr), "r"(phase) : "memory");
#endif
}

} // namespace sm90_mega_gate_detail

template <uint32_t kAlignedExperts, uint32_t kBlockTokens, uint32_t kBlockExperts, uint32_t kNumSplitK,
          uint32_t kNumStages, uint32_t kStagesPerMerge, uint32_t kTopK, uint32_t kScoringType,
          uint32_t kNumThreads, bool kScoreOnStore, bool kHasUnmappedIds, bool kHasPhysicalMap,
          bool kTrace = false, uint32_t kRoutingCtas = 1, bool kPersistent = false, bool kSwapOperands = false, bool kFusePreDispatch = false>
CUTLASS_GLOBAL void __launch_bounds__(kNumThreads, kPersistent and kNumThreads > 384 ? 1 : 0)
sm90_bf16_mega_gate_impl(const __grid_constant__ cute::TmaDescriptor tensor_map_x,
                         const __grid_constant__ cute::TmaDescriptor tensor_map_weight,
                         const float* bias, const float* image_bias, const bool* image_token_mask,
                         const bool* mask, const int* to_physical_map, const int* logical_count,
                         int64_t* topk_idx, int64_t* unmapped_topk_idx, float* topk_weights,
                         void* gmem_scratch, void* gmem_score_barriers,
                         uint32_t num_tokens, uint32_t hidden, uint32_t num_routed_experts,
                         uint32_t num_shared_experts, uint32_t num_duplicate_experts,
                         float routed_scaling_factor, int ep_rank, int64_t unmapped_topk_idx_stride,
                         const bool* fix_routing_mask, const bool* force_random,
                         uint64_t* trace_buffer, int trace_cta,
                         const __nv_bfloat16* quant_input, __nv_fp8_e4m3* pre_dispatch_x,
                         float* pre_dispatch_sf, uint32_t capacity) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900 and __CUDA_ARCH__ < 1000)) or defined(__CLION_IDE__)
    namespace gate = epilogue::mega_gate;
    namespace trace = sm90_mega_gate_trace;
    using Registers = layout::mega_gate::Sm90RegisterBudget;
    constexpr auto kMajor = cute::UMMA::Major::K;
    constexpr uint32_t kAtomK = layout::mega_gate::BLOCK_K;
    constexpr uint32_t kBlockK = kAtomK * kStagesPerMerge;
    constexpr uint32_t kSwizzle = 128;
    constexpr uint32_t kExpertTiles = kAlignedExperts / kBlockExperts;
    constexpr uint32_t kProducers = kExpertTiles * kNumSplitK;
    constexpr bool kClusterRoute = kRoutingCtas > 1;
    constexpr uint32_t kTmaUnroll = kPersistent ? 4 : 1;
    constexpr auto kActivationCacheHint = kPersistent
        ? cute::TMA::CacheHintSm90::EVICT_FIRST : cute::TMA::CacheHintSm90::EVICT_NORMAL;
    DG_STATIC_ASSERT(not kClusterRoute or (kExpertTiles == kRoutingCtas and kNumSplitK == 1),
                     "A routing cluster must produce the entire token tile");
    constexpr uint32_t kWarps = kNumThreads / 32;
    DG_STATIC_ASSERT(not kFusePreDispatch or (kPersistent and kSwapOperands), "Decode pre-dispatch fusion");
    constexpr uint32_t kTmaThread = Registers::kWarpgroupThreads;
    constexpr uint32_t kQuantWarps = Registers::kWarpgroupThreads / 32 - 1;
    constexpr uint32_t kFirstRouterWarp = kPersistent ? 8 : 0;
    constexpr uint32_t kRouterWarps = kWarps - kFirstRouterWarp;
    constexpr uint32_t kRouteStages = 2;
    DG_STATIC_ASSERT(kSwapOperands ? kBlockExperts == 64 : kBlockTokens == 64, "WGMMA M must be 64");
    DG_STATIC_ASSERT(not kPersistent or (kWarps <= 32 and kRouterWarps > 0),
                     "Persistent routing must fit a CTA and have router warps");
    DG_STATIC_ASSERT(not kPersistent or (kRoutingCtas == 1 and kNumThreads % 128 == 0),
                     "Register redistribution requires complete warpgroups");
    constexpr uint32_t kRouterWarpgroups = (kRouterWarps + 3) / 4;
    // Account for the entry allocation's eight-register rounding before distributing its pool.
    constexpr uint32_t kEntryRegisters = Registers::entry(kNumThreads);
    // Decode accumulators fit the entry allocation. Quantization uses the
    // otherwise idle TMA peers and needs a larger budget than the loader alone.
    constexpr uint32_t kMmaRegisters = kFusePreDispatch ? kEntryRegisters : Registers::kMma;
    constexpr uint32_t kTmaRegisters = kFusePreDispatch ? 2 * Registers::kTma : Registers::kTma;
    constexpr uint32_t kRouterRegisters = cute::min(Registers::kRouter,
        ((kEntryRegisters * kNumThreads / Registers::kWarpgroupThreads - kMmaRegisters - kTmaRegisters) /
          kRouterWarpgroups / Registers::kAllocationAlignment) * Registers::kAllocationAlignment);
    DG_STATIC_ASSERT(not kPersistent or kRouterRegisters >= 24,
                     "Router register budget is too small");
    DG_STATIC_ASSERT(not kPersistent or kProducers < layout::mega_gate::kSm90NumMaxLogicalCtas,
                     "A persistent worker must fit the score barrier epoch");
    constexpr uint32_t kExpertWaves = kAlignedExperts / 128;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using TraceTrack = trace::Track<kTrace, 3 + kWarps>;

    // Give each decode token a producer CTA when available. Its otherwise
    // idle routing warps cooperate on the expert-wise Split-K reduction.
    // All producer CTAs still publish into the global score barrier.
    constexpr uint32_t kTokenRoutingCtas = kPersistent and kSwapOperands
        ? cute::min(kProducers, kBlockTokens) : kProducers;
    constexpr bool kCooperativeDecode = kPersistent and kSwapOperands and kNumSplitK > 1;
    constexpr uint32_t kReducedRows = (kBlockTokens + kTokenRoutingCtas - 1) / kTokenRoutingCtas;
    __shared__ __align__(16) float route_reduced[kCooperativeDecode ? kReducedRows * kAlignedExperts : 1];
    __shared__ __align__(16) float route_sort_stash[kCooperativeDecode ? kReducedRows : 1][2 * (kAlignedExperts + 4)];
    __shared__ bool route_here;

    const uint32_t first_token_block = blockIdx.x / kProducers;
    uint32_t producer = blockIdx.x % kProducers;
    uint32_t expert_base = (producer % kExpertTiles) * kBlockExperts;
    uint32_t split = producer / kExpertTiles;
    const uint32_t k_blocks = hidden / (kBlockK * kNumSplitK);
    const uint32_t warp = cutlass::canonical_warp_idx_sync();
    const uint32_t lane = ptx::get_lane_idx();
    const layout::mega_gate::SM90Workspace<kNumSplitK, kBlockTokens, kAlignedExperts> workspace(
        gmem_scratch, gmem_score_barriers);

    cudaGridDependencySynchronize();
    constexpr uint32_t kMmaCols = [] {
        if constexpr (not kPersistent)
            return kBlockExperts;
        // A single WGMMA's accumulator operands must fit the CTA entry budget,
        // even when its warpgroup receives more registers after redistribution.
        // Account for two 64-bit shared descriptors and the accumulate predicate.
        constexpr uint32_t kOperandRegisters = Registers::kMmaOperandRegisters; // 5
        constexpr uint32_t kInstructionAlignment = 8;
        // prefill kBlockTokens=64 kBlockExperts=192, decode kBlockTokens=16 kBlockExperts=64
        constexpr uint32_t kOutputCols = kSwapOperands ? kBlockTokens : kBlockExperts; // prefill 192 decode 16
        for (uint32_t cols = kOutputCols; cols >= kInstructionAlignment; cols -= kInstructionAlignment) {
            const uint32_t accumulators = 64 * cols / Registers::kWarpgroupThreads; // p 64*192/128=96 decode 64*16/128=8
            // Swapped tiles also carry token-address and descriptor state.
            // Leave an equal register share for that state at instruction entry.
            if (kOutputCols % cols == 0 and accumulators + kOperandRegisters <= kEntryRegisters and
                (not kSwapOperands or accumulators <= kEntryRegisters / 2))
                return cols; // p 96 d 16
        }
        return kInstructionAlignment;
    }();
    constexpr uint32_t kMmaTiles = (kSwapOperands ? kBlockTokens : kBlockExperts) / kMmaCols; // prefill 192/kmmacols decode 16/kmmacols
    DG_STATIC_ASSERT(kMmaTiles * kMmaCols == (kSwapOperands ? kBlockTokens : kBlockExperts),
                     "WGMMA subtiles must cover the entire CTA output");
    using WGMMA = typename mma::sm90::BF16MMASelector<kMmaCols>::type;
    constexpr uint32_t kXElements = kBlockTokens * kBlockK;
    constexpr uint32_t kWeightElements = kBlockExperts * kBlockK;
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto* smem_x = reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer);
    auto* smem_weight = smem_x + kNumStages * kXElements;
    DG_STATIC_ASSERT(sizeof(Barrier) == sizeof(uint64_t), "Unexpected SM90 barrier size");
    __shared__ uint64_t barrier_storage[2 * kNumStages];
    auto* full = reinterpret_cast<Barrier*>(barrier_storage);
    auto* empty = full + kNumStages;
    __shared__ uint64_t route_ready[kPersistent ? kRouteStages : 1];
    __shared__ uint64_t route_empty[kPersistent ? kRouteStages : 1];
    __shared__ __align__(sizeof(float4)) float bias_cache[kPersistent ? 2 * kAlignedExperts : 1];
    __shared__ int logical_count_cache[kPersistent and kHasPhysicalMap ? kAlignedExperts : 1];
    const bool cache_logical_count = kPersistent and kHasPhysicalMap and
        layout::mega_gate::caches_logical_count(num_routed_experts, bias != nullptr,
                                               image_token_mask != nullptr, true);
    const auto* routed_logical_count = cache_logical_count ? logical_count_cache : logical_count;
    if (threadIdx.x < kNumStages) {
        full[threadIdx.x].init(1);
        empty[threadIdx.x].init(4);
        cutlass::arch::fence_barrier_init();
    }
    if constexpr (kPersistent) {
        if (threadIdx.x == 128) {
            cute::prefetch_tma_descriptor(&tensor_map_x);
            cute::prefetch_tma_descriptor(&tensor_map_weight);
        }
    }
    if constexpr (kPersistent) {
        if (threadIdx.x < kRouteStages) {
            cutlass::arch::ClusterBarrier::init(route_ready + threadIdx.x, kRoutingCtas);
            cutlass::arch::ClusterBarrier::init(route_empty + threadIdx.x, kRoutingCtas);
            cutlass::arch::fence_barrier_init();
        }
        for (uint32_t expert = threadIdx.x; expert < num_routed_experts; expert += kNumThreads) {
            if (bias != nullptr)
                bias_cache[expert] = bias[expert];
            if (image_bias != nullptr)
                bias_cache[kAlignedExperts + expert] = image_bias[expert];
            if constexpr (kHasPhysicalMap) {
                if (cache_logical_count)
                    logical_count_cache[expert] = logical_count[expert];
            }
        }
    }
    if constexpr (kClusterRoute) {
        cute::cluster_arrive();
        cute::cluster_wait();
    } else {
        __syncthreads();
    }

    const auto produce_tile = [&](const uint32_t token_block, const uint32_t iteration) {
        const uint32_t token_base = token_block * kBlockTokens;
        const uint32_t first_k_block = iteration * k_blocks;
        TraceTrack tma_trace(trace_buffer, trace_cta, 0, iteration == 0);
        constexpr uint32_t x_bytes = kXElements * sizeof(cutlass::bfloat16_t);
        constexpr uint32_t weight_bytes = kWeightElements * sizeof(cutlass::bfloat16_t);
        #pragma unroll kTmaUnroll
        for (uint32_t block = 0; block < k_blocks; ++block) {
            const uint32_t pipeline_block = first_k_block + block;
            // Continue the ring's phase across persistent token tiles.
            const uint32_t stage = pipeline_block % kNumStages;
            const uint32_t phase = (pipeline_block / kNumStages) & 1;
            const uint32_t k = (split * k_blocks + block) * kBlockK;
            tma_trace.record(trace::EmptyWaitBegin, block);
            empty[stage].wait(phase ^ 1);
            tma_trace.record(trace::EmptyWaitEnd, block);
            tma_trace.record(trace::TMAIssueBegin, block);
            tma::copy<kBlockK, kBlockTokens, kSwizzle, cutlass::bfloat16_t, false,
                          static_cast<uint64_t>(kActivationCacheHint)>(
                    &tensor_map_x, &full[stage], smem_x + stage * kXElements, k, token_base, 1);
            tma::copy<kBlockK, kBlockExperts, kSwizzle, cutlass::bfloat16_t>(
                    &tensor_map_weight, &full[stage], smem_weight + stage * kWeightElements, k, expert_base, 1);
            full[stage].arrive_and_expect_tx(x_bytes + weight_bytes);
            tma_trace.record(trace::TMAIssueEnd, block);
        }
        tma_trace.finish();
    };

    // Quantization is independent of the WGMMA stage ring. The extra BF16
    // reads trade L2 bandwidth for avoiding a new consumer on every stage.
    const auto quantize_tile = [&](const uint32_t token_block, const uint32_t iteration) {
        if constexpr (kFusePreDispatch) {
            constexpr uint32_t kVecElems = 4 * sizeof(uint4) / sizeof(__nv_bfloat16);
            constexpr uint32_t kScaleGroup = 128;
            constexpr uint32_t kThreadsPerGroup = kScaleGroup / kVecElems;
            const uint32_t qtid = threadIdx.x - kTmaThread - 32;
            constexpr uint32_t kQuantThreads = kQuantWarps * 32;
            const uint32_t vecs_per_token = hidden / kVecElems;
            const uint32_t tile_vecs = kBlockTokens * vecs_per_token;
            const uint32_t stride = kProducers * kQuantThreads;
            const uint32_t rounds = (tile_vecs + stride - 1) / stride;
            for (uint32_t round = 0; round < rounds; ++round) {
                const uint32_t task = producer * kQuantThreads + qtid + round * stride;
                const uint32_t row = task / vecs_per_token;
                const uint32_t token = token_block * kBlockTokens + row;
                const uint32_t col = task % vecs_per_token;
                const bool valid = row < kBlockTokens and token < num_tokens;
                // Tasks increase monotonically. An entirely empty warp has
                // no current or later SF subgroup to produce.
                if (__ballot_sync(0xffffffffu, valid) == 0) break;
                uint4 bits[kVecElems / 8];
                #pragma unroll
                for (uint32_t v = 0; v < kVecElems / 8; ++v) {
                    bits[v] = make_uint4(0, 0, 0, 0);
                    if (valid)
                        bits[v] = reinterpret_cast<const uint4*>(quant_input)[
                            (static_cast<uint64_t>(token) * vecs_per_token + col) * (kVecElems / 8) + v];
                }
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(bits);
                auto maxima = __floats2bfloat162_rn(0, 0);
                #pragma unroll
                for (uint32_t j = 0; j < kVecElems / 2; ++j)
                    maxima = __hmax2(maxima, __habs2(pairs[j]));
                const float2 max_pair = __bfloat1622float2(maxima);
                float local_max = fmaxf(max_pair.x, max_pair.y);
                // Invalid tail lanes still join their 128-element SF subgroup.
                local_max = math::warp_reduce<kThreadsPerGroup, false>(local_max, math::ReduceMax<float>{});
                const float raw_scale = fmaxf(local_max, 1e-10f) / 448.0f;
                const float inv_scale = 1.0f / raw_scale;
                uint32_t packed[kVecElems / 4];
                #pragma unroll
                for (uint32_t j = 0; j < kVecElems / 4; ++j) {
                    const float2 lo = __bfloat1622float2(pairs[2 * j]);
                    const float2 hi = __bfloat1622float2(pairs[2 * j + 1]);
                    const auto a = __nv_cvt_float2_to_fp8x2(
                        make_float2(lo.x * inv_scale, lo.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
                    const auto b = __nv_cvt_float2_to_fp8x2(
                        make_float2(hi.x * inv_scale, hi.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
                    packed[j] = static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
                }
                if (valid) {
                    #pragma unroll
                    for (uint32_t v = 0; v < kVecElems / 16; ++v)
                        reinterpret_cast<uint4*>(pre_dispatch_x)[
                            (static_cast<uint64_t>(token) * vecs_per_token + col) * (kVecElems / 16) + v] =
                            make_uint4(packed[4 * v], packed[4 * v + 1], packed[4 * v + 2], packed[4 * v + 3]);
                    if (col % kThreadsPerGroup == 0)
                        pre_dispatch_sf[static_cast<uint64_t>(token) * (hidden / kScaleGroup) + col / kThreadsPerGroup] = raw_scale;
                }
            }
        }
    };

    const auto project_tile = [&](const uint32_t token_block, const uint32_t iteration) {
        const uint32_t valid_tokens = cute::min(kBlockTokens, num_tokens - token_block * kBlockTokens);
        const uint32_t first_k_block = iteration * k_blocks;
        auto* partial = workspace.get_score_ptr(token_block, split) + expert_base;
        TraceTrack mma_trace(trace_buffer, trace_cta, 1, threadIdx.x == 0 and iteration == 0);
        auto x_desc = mma::sm90::make_gmma_desc<kMajor, kBlockTokens, kAtomK, kSwizzle>(smem_x, 0, 0);
        auto weight_desc = mma::sm90::make_gmma_desc<kMajor, kBlockExperts, kAtomK, kSwizzle>(smem_weight, 0, 0);
        const uint32_t x_desc_lo = x_desc.reg32_[0];
        const uint32_t weight_desc_lo = weight_desc.reg32_[0];
        const uint32_t lane_x_desc = x_desc_lo + lane * kXElements * sizeof(cutlass::bfloat16_t) / 16;
        const uint32_t lane_weight_desc = weight_desc_lo + lane * kWeightElements * sizeof(cutlass::bfloat16_t) / 16;
        const auto release_stage = [&](const uint32_t stage) {
            if (lane == 0) {
                empty[stage].arrive();
            }
        };
        float accum[kMmaTiles][WGMMA::kNumAccum] = {};

        for (uint32_t block = 0; block < k_blocks; ++block) {
            const uint32_t pipeline_block = first_k_block + block;
            const uint32_t stage = pipeline_block % kNumStages;
            const uint32_t phase = (pipeline_block / kNumStages) & 1;
            const uint32_t x_stage_desc = kPersistent
                ? ptx::exchange(lane_x_desc, stage) : x_desc_lo + stage * kXElements * sizeof(cutlass::bfloat16_t) / 16;
            const uint32_t weight_stage_desc = kPersistent
                ? ptx::exchange(lane_weight_desc, stage)
                : weight_desc_lo + stage * kWeightElements * sizeof(cutlass::bfloat16_t) / 16;
            mma_trace.record(trace::FullWaitBegin, block);
            full[stage].wait(phase);
            mma_trace.record(trace::FullWaitEnd, block);
            mma_trace.record(trace::WGMMAIssueBegin, block);
            #pragma unroll
            for (auto& tile_accum : accum) {
                #pragma unroll
                for (auto& value : tile_accum)
                    ptx::warpgroup_fence_operand(value);
            }
            ptx::warpgroup_arrive();
            #pragma unroll
            for (uint32_t k = 0; k < kBlockK; k += WGMMA::K) {
                const uint32_t atom = k / kAtomK;
                if constexpr (not kSwapOperands)
                    x_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<kMajor, kBlockTokens, kAtomK, kSwizzle, nv_bfloat16>(
                        x_stage_desc, 0, k % kAtomK, atom * kBlockTokens * kAtomK);
                #pragma unroll
                for (uint32_t tile = 0; tile < kMmaTiles; ++tile) {
                    if constexpr (kSwapOperands)
                        x_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<kMajor, kBlockTokens, kAtomK, kSwizzle, nv_bfloat16>(
                            x_stage_desc, tile * kMmaCols, k % kAtomK, atom * kBlockTokens * kAtomK);
                    weight_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<kMajor, kBlockExperts, kAtomK, kSwizzle, nv_bfloat16>(
                        weight_stage_desc,
                        kSwapOperands ? 0 : tile * kMmaCols, k % kAtomK, atom * kBlockExperts * kAtomK);
                    if constexpr (kSwapOperands)
                        WGMMA::wgmma(weight_desc, x_desc, accum[tile], block != 0 or k != 0);
                    else
                        WGMMA::wgmma(x_desc, weight_desc, accum[tile], block != 0 or k != 0);
                }
            }
            ptx::warpgroup_commit_batch();
            mma_trace.record(trace::WGMMAIssueEnd, block);
            mma_trace.record(trace::WGMMAWaitBegin, block);
            ptx::warpgroup_wait<1>();
            mma_trace.record(trace::WGMMAWaitEnd, block);
            if (block > 0)
                release_stage((pipeline_block - 1) % kNumStages);
        }
        mma_trace.record(trace::DrainBegin);
        ptx::warpgroup_wait<0>();
        mma_trace.record(trace::DrainEnd);
        #pragma unroll
        for (auto& tile_accum : accum) {
            #pragma unroll
            for (auto& value : tile_accum)
                ptx::warpgroup_fence_operand(value);
        }
        release_stage((first_k_block + k_blocks - 1) % kNumStages);

        const uint32_t row = warp * 16 + lane / 4;
        const uint32_t col = (lane % 4) * 2;
        constexpr uint32_t kStoreScoring = kScoreOnStore ? kScoringType :
            static_cast<uint32_t>(layout::mega_gate::ScoringType::Identity);
        const auto score_pair = [](const float first, const float second) {
            return make_float2(gate::apply_scoring<kStoreScoring>(first), gate::apply_scoring<kStoreScoring>(second));
        };
        mma_trace.record(trace::ScratchBegin);
        #pragma unroll
        for (uint32_t tile = 0; tile < kMmaTiles; ++tile) {
            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                if constexpr (kSwapOperands) {
                    const uint32_t token = tile * kMmaCols + col + i * 8;
                    const auto first = score_pair(accum[tile][i * 4], accum[tile][i * 4 + 1]);
                    const auto second = score_pair(accum[tile][i * 4 + 2], accum[tile][i * 4 + 3]);
                    if (token < valid_tokens) {
                        partial[token * kAlignedExperts + row] = first.x;
                        partial[token * kAlignedExperts + row + 8] = second.x;
                    }
                    if (token + 1 < valid_tokens) {
                        partial[(token + 1) * kAlignedExperts + row] = first.y;
                        partial[(token + 1) * kAlignedExperts + row + 8] = second.y;
                    }
                } else {
                    if (row < valid_tokens)
                        reinterpret_cast<float2*>(partial + row * kAlignedExperts + tile * kMmaCols + col)[i * 4] =
                            score_pair(accum[tile][i * 4], accum[tile][i * 4 + 1]);
                    if (row + 8 < valid_tokens)
                        reinterpret_cast<float2*>(partial + (row + 8) * kAlignedExperts + tile * kMmaCols + col)[i * 4] =
                            score_pair(accum[tile][i * 4 + 2], accum[tile][i * 4 + 3]);
                }
            }
        }
        mma_trace.record(trace::ScratchEnd);
        mma_trace.finish();
    };

    const auto route_tile = [&](const uint32_t token_block, const uint32_t iteration, const uint32_t cluster_rank) {
        const uint32_t token_base = token_block * kBlockTokens;
        const uint32_t valid_tokens = cute::min(kBlockTokens, num_tokens - token_base);
        const auto load_reduced_score = [&](const uint32_t row, const uint32_t expert) {
            float value = 0.0f;
            #pragma unroll
            for (uint32_t part = 0; part < kNumSplitK; ++part)
                value += workspace.get_score_ptr(token_block, part)[row * kAlignedExperts + expert];
            return value;
        };

        const uint32_t first_row = kPersistent
            ? (cluster_rank < kTokenRoutingCtas
                ? (warp - kFirstRouterWarp) * kTokenRoutingCtas + cluster_rank : kBlockTokens)
            : warp - kFirstRouterWarp + cluster_rank * kRouterWarps;
        TraceTrack route_trace(trace_buffer, trace_cta, 3 + warp, lane == 0 and first_row < valid_tokens and iteration == 0);
        route_trace.record(trace::RouteBegin, token_base + first_row);
        constexpr uint32_t kRowStride = kRouterWarps * (kPersistent ? kTokenRoutingCtas : kRoutingCtas);
        for (uint32_t row = first_row; row < valid_tokens; row += kRowStride) {
            const uint32_t token = token_base + row;
            const uint32_t output_topk = kTopK + num_shared_experts;
            if (mask != nullptr and not mask[token]) {
                if (lane < output_topk) {
                    topk_idx[token * output_topk + lane] = -1;
                    topk_weights[token * output_topk + lane] = 0.0f;
                }
                if constexpr (kHasUnmappedIds) {
                    if (lane < kTopK)
                        unmapped_topk_idx[token * unmapped_topk_idx_stride + lane] = -1;
                }
                continue;
            }
            if (force_random != nullptr and force_random[token]) {
                gate::store_random_topk_token<kTopK, kHasUnmappedIds, kHasPhysicalMap>(
                    token, lane, num_routed_experts, num_shared_experts, logical_count, ep_rank,
                    unmapped_topk_idx_stride, topk_idx, unmapped_topk_idx, topk_weights);
                continue;
            }

            int selected = -1;
            float selected_score = 0.0f;
            if (fix_routing_mask != nullptr and fix_routing_mask[token]) {
                if (lane < kTopK) {
                    selected = static_cast<int>(unmapped_topk_idx[token * unmapped_topk_idx_stride + lane]);
                    DG_TRAP_ONLY_DEVICE_ASSERT(selected >= 0 and selected < static_cast<int>(num_routed_experts));
                    selected_score = load_reduced_score(row, selected);
                    if constexpr (not kScoreOnStore)
                        selected_score = gate::apply_scoring<kScoringType>(selected_score);
                }
            } else if constexpr (kCooperativeDecode and kTopK <= layout::mega_gate::Sm90PrefillTile::kMaxTopK) {
                const bool image = image_token_mask != nullptr and image_token_mask[token];
                const float* selection_bias = image ? image_bias : bias;
                if (selection_bias != nullptr)
                    selection_bias = bias_cache + (image ? kAlignedExperts : 0);
                float values[kExpertWaves * 4];
                const uint32_t local_row = row / kTokenRoutingCtas;
                #pragma unroll
                for (uint32_t v = 0; v < kExpertWaves; ++v)
                    *reinterpret_cast<float4*>(values + v * 4) = ptx::ld_shared(
                        reinterpret_cast<const float4*>(route_reduced + local_row * kAlignedExperts +
                                                        lane * kExpertWaves * 4 + v * 4));
                // Cooperative reduction already applied nonlinear scoring when
                // ranking uses a bias. Without a bias, rank raw logits and apply
                // the monotone scoring function only to the selected values.
                sm90_mega_gate_prefill_detail::route<kScoringType, kExpertWaves, kTopK, false>(
                    values, selection_bias, route_sort_stash[local_row], lane, selected, selected_score);
                if constexpr (not kScoreOnStore)
                    if (lane < kTopK and selection_bias == nullptr)
                        selected_score = gate::apply_scoring<kScoringType>(selected_score);
            } else {
                const bool is_image = image_token_mask != nullptr and image_token_mask[token];
                const auto* selection_bias = is_image ? image_bias : bias;
                if constexpr (kPersistent) {
                    if (selection_bias != nullptr)
                        selection_bias = bias_cache + (is_image ? kAlignedExperts : 0);
                }
                float scores[kExpertWaves * 4];
                float unbiased[kExpertWaves * 4];
                bool scores_are_finite = true;
                // Fetch all expert waves before the nonlinear scoring chain.
                #pragma unroll
                for (uint32_t wave = 0; wave < kExpertWaves; ++wave) {
                    const uint32_t expert = wave * 128 + lane * 4;
                    float4 values = {};
                    if constexpr (kCooperativeDecode) {
                        values = ptx::ld_shared(reinterpret_cast<const float4*>(route_reduced +
                            (row / kTokenRoutingCtas) * kAlignedExperts + expert));
                    } else {
                        #pragma unroll
                        for (uint32_t part = 0; part < kNumSplitK; ++part) {
                            const auto* source = workspace.get_score_ptr(token_block, part) + row * kAlignedExperts + expert;
                            const auto partial_scores = ptx::ld_global(reinterpret_cast<const float4*>(source));
                            values.x += partial_scores.x;
                            values.y += partial_scores.y;
                            values.z += partial_scores.z;
                            values.w += partial_scores.w;
                        }
                    }
                    *reinterpret_cast<float4*>(scores + wave * 4) = values;
                }
                #pragma unroll
                for (uint32_t wave = 0; wave < kExpertWaves; ++wave) {
                    const uint32_t expert = wave * 128 + lane * 4;
                    auto& values = *reinterpret_cast<float (*)[4]>(scores + wave * 4);
                    #pragma unroll
                    for (uint32_t i = 0; i < 4; ++i) {
                        if (expert + i < num_routed_experts)
                            scores_are_finite = scores_are_finite and isfinite(values[i]);
                    }
                    if constexpr (not kScoreOnStore and not kCooperativeDecode) {
                        if (selection_bias != nullptr)
                            gate::apply_scoring<kScoringType>(values);
                    }
                    float4 bias_values = {};
                    if constexpr (kPersistent) {
                        if (selection_bias != nullptr)
                            bias_values = ptx::ld_shared(reinterpret_cast<const float4*>(selection_bias + expert));
                    } else if (selection_bias != nullptr) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 4; ++i) {
                            if (expert + i < num_routed_experts)
                                reinterpret_cast<float*>(&bias_values)[i] = selection_bias[expert + i];
                        }
                    }
                    #pragma unroll
                    for (uint32_t i = 0; i < 4; ++i) {
                        const float value = values[i];
                        if constexpr (kNumSplitK > 1)
                            unbiased[wave * 4 + i] = value;
                        values[i] = expert + i < num_routed_experts
                            ? value + reinterpret_cast<const float*>(&bias_values)[i]
                            : -cute::numeric_limits<float>::infinity();
                    }
                }
                DG_TRAP_ONLY_DEVICE_ASSERT(scores_are_finite);
                gate::select_warp_topk<kExpertWaves, kTopK>(scores, 0, selected);
                DG_TRAP_ONLY_DEVICE_ASSERT(lane >= kTopK or (selected >= 0 and selected < static_cast<int>(num_routed_experts)));
                if constexpr (kNumSplitK > 1) {
                    selected_score = gate::select_warp_expert_value<kExpertWaves>(unbiased, 0, selected);
                    if constexpr (not kScoreOnStore) {
                        if (lane < kTopK and selection_bias == nullptr)
                            selected_score = gate::apply_scoring<kScoringType>(selected_score);
                    }
                } else if (lane < kTopK) {
                    selected_score = load_reduced_score(row, selected);
                    if constexpr (not kScoreOnStore)
                        selected_score = gate::apply_scoring<kScoringType>(selected_score);
                }
            }
            if (lane >= kTopK) {
                selected_score = 0.0f;
            }
            gate::store_topk_token<kTopK, kHasUnmappedIds, kHasPhysicalMap>(
                token, lane, num_routed_experts, num_shared_experts, num_duplicate_experts, routed_scaling_factor,
                ep_rank, unmapped_topk_idx_stride, to_physical_map, logical_count, routed_logical_count,
                topk_idx, unmapped_topk_idx, topk_weights, selected, selected_score);
        }
        route_trace.record(trace::RouteEnd, token_base + first_row);
        route_trace.finish();
    };

    if constexpr (kPersistent) {
        using namespace sm90_mega_gate_detail;
        const uint32_t worker_groups = gridDim.x / kProducers;
        const uint32_t token_blocks = (num_tokens + kBlockTokens - 1) / kBlockTokens;
        const auto for_each_tile = [&](const auto& task) {
            for (uint32_t iteration = 0, tile = first_token_block; tile < token_blocks;
                 ++iteration, tile += worker_groups)
                task(tile, iteration);
        };
        // Keep each role's entire persistent loop inside its register-allocation branch.
        // Reconverging before WGMMA would reset the compiler's budget to the CTA entry limit.
        if (warp < 4) {
            if constexpr (not kFusePreDispatch)
                cutlass::arch::warpgroup_reg_alloc<kMmaRegisters>();
            for_each_tile([&](const uint32_t tile, const uint32_t iteration) {
                const uint32_t slot = iteration % kRouteStages;
                const uint32_t phase = (iteration / kRouteStages) & 1;
                wait_routing_barrier(route_empty + slot, phase ^ 1);
                project_tile(tile, iteration);
                cutlass::arch::NamedBarrier::sync(128, 0);
                if (threadIdx.x == 0)
                    arrive_routing_barrier(route_ready + slot);
            });
        } else if (warp < kFirstRouterWarp) {
            cutlass::arch::warpgroup_reg_dealloc<kTmaRegisters>();
            if constexpr (kFusePreDispatch) {
                if (warp > kTmaThread / 32) {
                    const uint32_t qtid = threadIdx.x - kTmaThread - 32;
                    constexpr uint32_t kQuantThreads = kQuantWarps * 32;
                    const uint32_t topk = kTopK + num_shared_experts;
                    // Larger token tiles prioritize the activation reads and
                    // quantization before independent padding stores compete
                    // for LSU issue bandwidth. Keep narrow tiles' shorter path.
                    if constexpr (kBlockTokens >= WGMMA::M) for_each_tile(quantize_tile);
                    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kQuantThreads + qtid;
                         slot < static_cast<uint64_t>(capacity - num_tokens) * topk;
                         slot += static_cast<uint64_t>(gridDim.x) * kQuantThreads) {
                        topk_idx[static_cast<uint64_t>(num_tokens) * topk + slot] = -1;
                        topk_weights[static_cast<uint64_t>(num_tokens) * topk + slot] = 0.0f;
                    }
                    if constexpr (kBlockTokens < WGMMA::M) for_each_tile(quantize_tile);
                } else {
                    for_each_tile([&](const uint32_t tile, const uint32_t iteration) {
                        if (threadIdx.x == kTmaThread)
                            produce_tile(tile, iteration);
                    });
                }
            } else {
                for_each_tile([&](const uint32_t tile, const uint32_t iteration) {
                    if (threadIdx.x == 128)
                        produce_tile(tile, iteration);
                });
            }
        } else {
            if constexpr (kRouterRegisters < kEntryRegisters)
                cutlass::arch::warpgroup_reg_dealloc<kRouterRegisters>();
            else
                cutlass::arch::warpgroup_reg_alloc<kRouterRegisters>();
            for_each_tile([&](const uint32_t tile, const uint32_t iteration) {
                const uint32_t slot = iteration % kRouteStages;
                const uint32_t phase = (iteration / kRouteStages) & 1;
                TraceTrack publish_trace(trace_buffer, trace_cta, 2,
                                         threadIdx.x == kFirstRouterWarp * 32 and iteration == 0);
                publish_trace.record(trace::PublishBegin);
                // Initialize the epoch while WGMMA is still producing scores.
                using ScoreBarrier = sched::mega_gate::ScoreBarrier<kProducers, layout::mega_gate::kSm90NumMaxLogicalCtas>;
                auto* score_barrier = workspace.get_score_barrier_ptr(tile);
                if (threadIdx.x == kFirstRouterWarp * 32) {
                    if (producer == 0)
                        ScoreBarrier::init(score_barrier);
                    else
                        ScoreBarrier::wait_init(score_barrier);
                }
                // Only the publication leader consumes the shared ready phase.
                // Its local acquire and the router join below publish scores to
                // every consumer, so the slot can be returned before the grid wait.
                if (threadIdx.x == kFirstRouterWarp * 32) {
                    wait_routing_barrier(route_ready + slot, phase);
                    arrive_routing_barrier(route_empty + slot);
                    ScoreBarrier::arrive(score_barrier);
                    ScoreBarrier::wait(score_barrier);
                }
                cutlass::arch::NamedBarrier::sync(kRouterWarps * 32, 1);
                if constexpr (kCooperativeDecode) {
                    constexpr uint32_t kValues = sizeof(float4) / sizeof(float);
                    constexpr uint32_t kVectorsPerRow = kAlignedExperts / kValues;
                    if (producer < kTokenRoutingCtas) {
                        for (uint32_t vector = threadIdx.x - kFirstRouterWarp * 32;
                             vector < kReducedRows * kVectorsPerRow; vector += kRouterWarps * 32) {
                            const uint32_t local_row = vector / kVectorsPerRow;
                            const uint32_t row = local_row * kTokenRoutingCtas + producer;
                            const uint32_t expert = (vector % kVectorsPerRow) * kValues;
                            const uint32_t token = tile * kBlockTokens + row;
                            if (row < kBlockTokens and token < num_tokens) {
                                float values[kValues] = {};
                                #pragma unroll
                                for (uint32_t part = 0; part < kNumSplitK; ++part) {
                                    const auto partial = ptx::ld_global(reinterpret_cast<const float4*>(
                                        workspace.get_score_ptr(tile, part) + row * kAlignedExperts + expert));
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kValues; ++i)
                                        values[i] += reinterpret_cast<const float*>(&partial)[i];
                                }
                                const bool image = image_token_mask != nullptr and image_token_mask[token];
                                if constexpr (not kScoreOnStore) {
                                    if ((image ? image_bias : bias) != nullptr)
                                        gate::apply_scoring<kScoringType>(values);
                                }
                                *reinterpret_cast<float4*>(route_reduced + local_row * kAlignedExperts + expert) =
                                    *reinterpret_cast<float4*>(values);
                            }
                        }
                    }
                    // Every helper finishes publishing shared scores before
                    // the token-owning warp starts selection.
                    cutlass::arch::NamedBarrier::sync(kRouterWarps * 32, 1);
                }
                publish_trace.record(trace::PublishEnd);
                publish_trace.record(trace::RouteWinner);
                publish_trace.finish();
                route_tile(tile, iteration, producer);
                // Tile-private global scores remain valid after slot reuse.
                // The next router join or final CTA join completes this iteration.
            });
        }
        // Join the CTA's roles before releasing shared barrier storage.
        cute::cluster_arrive();
        cute::cluster_wait();
    } else {
        const uint32_t token_blocks = (num_tokens + kBlockTokens - 1) / kBlockTokens;
        for (uint32_t logical_cta = blockIdx.x, iteration = 0;
             logical_cta < token_blocks * kProducers; logical_cta += gridDim.x, ++iteration) {
            const uint32_t tile = logical_cta / kProducers;
            producer = logical_cta % kProducers;
            expert_base = (producer % kExpertTiles) * kBlockExperts;
            split = producer / kExpertTiles;
            if (threadIdx.x == 128)
                produce_tile(tile, iteration);
            else if (warp < 4)
                project_tile(tile, iteration);

            TraceTrack publish_trace(trace_buffer, trace_cta, 2, threadIdx.x == 0 and iteration == 0);
            if constexpr (kClusterRoute) {
                publish_trace.record(trace::PublishBegin);
                cute::cluster_arrive();
                cute::cluster_wait();
                publish_trace.record(trace::PublishEnd);
                publish_trace.record(trace::RouteWinner);
                publish_trace.finish();
                route_tile(tile, iteration, cute::block_rank_in_cluster());
                // Both ranks finish routing before reusing the cluster's pipeline.
                cute::cluster_arrive();
                cute::cluster_wait();
            } else {
                // Only the last producer routes. No CTA waits for queued work.
                __syncthreads();
                if (threadIdx.x == 0) {
                    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> arrivals(*workspace.get_score_barrier_ptr(tile));
                    publish_trace.record(trace::PublishBegin);
                    route_here = arrivals.fetch_add(1, cuda::memory_order_acq_rel) == kProducers - 1;
                    if (route_here)
                        arrivals.store(0, cuda::memory_order_relaxed);
                    publish_trace.record(trace::PublishEnd);
                    if (route_here)
                        publish_trace.record(trace::RouteWinner);
                    publish_trace.finish();
                }
                __syncthreads();
                if (route_here)
                    route_tile(tile, iteration, 0);
                // Continue full/empty phases and release all per-tile readers.
                __syncthreads();
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports SM90-family GPUs");
#endif
}

} // namespace deep_gemm
