#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/epilogue/mega_gate.cuh>
#include <deep_gemm/impls/sm90_mega_gate_prefill_scoring.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/mega_gate.cuh>

namespace deep_gemm {
template <uint32_t kExperts, uint32_t kHidden, uint32_t kTopK, uint32_t kScoringType,
          uint32_t kStages, uint32_t kQuantWgs, uint32_t kMathRegs,
          uint32_t kQuantRegs, bool kFuse, uint32_t kSplits, bool kTmaOutput,
          bool kSharedQuant, uint32_t kLoaderRegs>
CUTLASS_GLOBAL void __launch_bounds__((3 + kQuantWgs) * 128, 1)
sm90_bf16_mega_gate_prefill_impl(
    const __grid_constant__ cute::TmaDescriptor tensor_map_x,
    const __grid_constant__ cute::TmaDescriptor tensor_map_w,
    const __grid_constant__ cute::TmaDescriptor tensor_map_d,
    const __nv_bfloat16* x, const float* bias, const float* image_bias,
    const bool* image_mask, const bool* mask, float* logits, uint64_t* barriers,
    __nv_fp8_e4m3* quant_x, float* quant_sf, int64_t* ids, float* weights,
    uint32_t tokens, uint32_t capacity, float scaling) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    namespace gate = epilogue::mega_gate;
    constexpr auto kMajor = cute::UMMA::Major::K;
    using Tile = layout::mega_gate::Sm90PrefillTile;
    constexpr uint32_t kM = Tile::kTokens, kN = Tile::kExperts, kK = Tile::kHidden;
    constexpr uint32_t kThreads = (3 + kQuantWgs) * 128;
    constexpr uint64_t kCacheX = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST);
    constexpr uint64_t kCacheW = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
    constexpr uint32_t kGroups = kExperts / kN, kBlocks = kHidden / (kK * kSplits), kProducers = kGroups * kSplits;
    constexpr uint32_t kPending = kFuse ? 0 : 1;
    constexpr uint32_t kEntry = layout::mega_gate::Sm90RegisterBudget::entry(kThreads);
    constexpr uint32_t kMathThreads = Tile::kMathWarpgroups * 128, kMathWarps = kMathThreads / 32;
    constexpr uint32_t kTmaWarp = kMathWarps + 2;
    constexpr uint32_t kWaves = kExperts / 128, kVec = Tile::kQuantVectorElements, kScaleThreads = 128 / kVec;
    constexpr uint32_t kQuantThreads = kThreads - kMathThreads - 32;
    constexpr uint32_t kRowsPerNGroup = (kM + kGroups - 1) / kGroups;
    static_assert(!kSharedQuant || (kFuse && kQuantWgs > 0 && kBlocks % 2 == 0 &&
        kStages % (2 * kQuantWgs) == 0 && kRowsPerNGroup * kScaleThreads <= 128));
    static_assert(kExperts % kN == 0 && kExperts % 128 == 0 && kHidden % 128 == 0);
    static_assert(kSplits > 0 && kHidden % (kK * kSplits) == 0);
    static_assert(kStages <= 16 && kTopK <= 8);
    static_assert(2 * kMathRegs + kLoaderRegs + kQuantWgs * kQuantRegs <= kEntry * (3 + kQuantWgs));
    static_assert(kMathRegs > kEntry and kQuantRegs < kEntry);
    using WGMMA = typename mma::sm90::BF16MMASelector<kN>::type;
    static_assert(WGMMA::kNumAccum + 5 <= kEntry);
    static_assert(kM == Tile::kMathWarpgroups * WGMMA::M);
    static_assert((kThreads / 32) * 2 * (kExperts + 4) * sizeof(float) <=
                  kStages * (kM + kN) * kK * sizeof(__nv_bfloat16));
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using ScoreBarrier = sched::mega_gate::ScoreBarrier<kProducers, layout::mega_gate::kSm90NumMaxLogicalCtas>;
    extern __shared__ __align__(1024) uint8_t smem[];
    auto* sx = reinterpret_cast<cutlass::bfloat16_t*>(smem);
    auto* sw = sx + kStages * kM * kK;
    auto* score_output = reinterpret_cast<float*>(sw + kStages * kN * kK);
    __shared__ uint64_t barrier_storage[2 * kStages];
    auto* full = reinterpret_cast<Barrier*>(barrier_storage);
    auto* empty = full + kStages;
    auto* route_values = reinterpret_cast<float (*)[2 * (kExperts + 4)]>(smem);
    const uint32_t tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid / 32, 0), lane = tid % 32;
    const uint32_t producer = blockIdx.x % kProducers, group = producer % kGroups, split = producer / kGroups;
    const uint32_t worker = blockIdx.x / kProducers;
    const uint32_t workers = gridDim.x / kProducers, tiles = (tokens + kM - 1) / kM;
    const uint32_t padded_tokens = tiles * kM;
    if (tid == kMathThreads) {
        cute::prefetch_tma_descriptor(&tensor_map_x);
        cute::prefetch_tma_descriptor(&tensor_map_w);
        if constexpr (kTmaOutput) cute::prefetch_tma_descriptor(&tensor_map_d);
        #pragma unroll
        for (uint32_t s = 0; s < kStages; ++s) {
            full[s].init(1);
            empty[s].init(kMathWarps + (kSharedQuant ? 4 : 0));
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();
    cudaGridDependencySynchronize();
    uint32_t stage_index = 0, pipeline_phase = 0;
    if (warp < kMathWarps) {
        cutlass::arch::warpgroup_reg_alloc<kMathRegs>();
        const uint32_t wg = __shfl_sync(0xffffffffu, tid / 128, 0), w = warp % 4;
        for (uint32_t tile = worker, iteration = 0; tile < tiles; tile += workers, ++iteration) {
            const uint32_t token_base = tile * kM;
            {
                float accum[WGMMA::kNumAccum] = {};
                auto a = mma::sm90::make_gmma_desc<kMajor, kM, kK, 128>(sx, wg * 64, 0);
                auto b = mma::sm90::make_gmma_desc<kMajor, kN, kK, 128>(sw, 0, 0);
                const uint32_t alo = __shfl_sync(0xffffffffu, a.reg32_[0], 0), blo = __shfl_sync(0xffffffffu, b.reg32_[0], 0);
                for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                    const uint32_t s = stage_index;
                    const uint32_t phase = pipeline_phase;
                    full[s].wait(phase);
                    #pragma unroll
                    for (auto& v : accum) ptx::warpgroup_fence_operand(v);
                    ptx::warpgroup_arrive();
                    #pragma unroll
                    for (uint32_t k = 0; k < kK; k += WGMMA::K) {
                        a.reg32_[0] = mma::sm90::advance_gmma_desc_lo<kMajor,kM,kK,128,nv_bfloat16>(
                            alo + s * kM * kK * 2 / 16, 0, k);
                        b.reg32_[0] = mma::sm90::advance_gmma_desc_lo<kMajor,kN,kK,128,nv_bfloat16>(
                            blo + s * kN * kK * 2 / 16, 0, k);
                        WGMMA::wgmma(a, b, accum, 1);
                    }
                    ptx::warpgroup_commit_batch();
                    #pragma unroll
                    for (auto& v : accum) ptx::warpgroup_fence_operand(v);
                    if (kb >= kPending) {
                        ptx::warpgroup_wait<kPending>();
                        if (lane == 0)
                            empty[kPending == 0 ? s : (iteration * kBlocks + kb - kPending) % kStages].arrive();
                    }
                    stage_index = stage_index == kStages - 1 ? 0 : stage_index + 1;
                    pipeline_phase ^= stage_index == 0;
                }
                if constexpr (kPending > 0) ptx::warpgroup_wait<0>();
                #pragma unroll
                for (uint32_t last = kBlocks - kPending; last < kBlocks; ++last)
                    if (lane == 0) empty[(iteration * kBlocks + last) % kStages].arrive();
                #pragma unroll
                for (auto& v : accum) ptx::warpgroup_fence_operand(v);
                if constexpr (kTmaOutput) {
                    auto* output = score_output + wg * WGMMA::M * kN;
                    const uint32_t row = w * 16 + lane / 4, col = lane % 4 * 2;
                    const auto physical = [](uint32_t row, uint32_t col) {
                        return (col / 32) * WGMMA::M * 32 + ((row * 32 + col % 32) ^ ((row & 7) * 4));
                    };
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                        *reinterpret_cast<float2*>(output + physical(row, col + i * 8)) = make_float2(accum[i*4], accum[i*4+1]);
                        *reinterpret_cast<float2*>(output + physical(row + 8, col + i * 8)) = make_float2(accum[i*4+2], accum[i*4+3]);
                    }
                    cute::tma_store_fence();
                    cutlass::arch::NamedBarrier::sync(128, 4 + wg);
                    if (w == 0 && lane < kN / 32) {
                        cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, output + lane * WGMMA::M * 32,
                            group * kN + lane * 32, split * padded_tokens + token_base + wg * WGMMA::M);
                        cute::tma_store_arrive();
                        // Wait for global writes, rather than the .read variant
                        // that only permits the shared source to be reused.
                        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                    }
                    cutlass::arch::NamedBarrier::sync(128, 4 + wg);
                } else {
                    const uint32_t row = wg * WGMMA::M + w * 16 + lane / 4;
                    const uint32_t col = lane % 4 * 2;
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                        const uint32_t expert = group * kN + col + i * 8;
                        if (token_base + row < tokens)
                            *reinterpret_cast<float2*>(logits + (static_cast<uint64_t>(split) * padded_tokens + token_base + row) * kExperts + expert) =
                                make_float2(accum[i*4], accum[i*4+1]);
                        if (token_base + row + 8 < tokens)
                            *reinterpret_cast<float2*>(logits + (static_cast<uint64_t>(split) * padded_tokens + token_base + row + 8) * kExperts + expert) =
                                make_float2(accum[i*4+2], accum[i*4+3]);
                    }
                }

            }
        }
    } else {
        if constexpr (kSharedQuant) {
            if (warp < kMathWarps + 4) cutlass::arch::warpgroup_reg_dealloc<kLoaderRegs>();
            else cutlass::arch::warpgroup_reg_dealloc<kQuantRegs>();
        } else cutlass::arch::warpgroup_reg_dealloc<kQuantRegs>();
        if (warp == kMathWarps && lane == 0) {
            auto* score_barrier = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(barriers) +
                worker * layout::mega_gate::kScoreBarrierLineBytes);
            if (producer == 0) ScoreBarrier::init(score_barrier);
            else ScoreBarrier::wait_init(score_barrier);
        }
        if (warp == kTmaWarp) {
            for (uint32_t tile = worker; tile < tiles; tile += workers) {
                const uint32_t token_base = tile * kM;
                if (lane == 0) {
                    #pragma unroll 4
                    for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                        const uint32_t s = stage_index;
                        const uint32_t phase = pipeline_phase;
                        empty[s].wait(phase ^ 1);
                        tma::copy<kK,kM,128,cutlass::bfloat16_t,false,kCacheX>(
                            &tensor_map_x,&full[s],sx+s*kM*kK,(split*kBlocks+kb)*kK,token_base,1,0);
                        tma::copy<kK,kN,128,cutlass::bfloat16_t,false,kCacheW>(
                            &tensor_map_w,&full[s],sw+s*kN*kK,(split*kBlocks+kb)*kK,group*kN,1,0);
                        full[s].arrive_and_expect_tx((kM+kN)*kK*2);
                        stage_index = stage_index == kStages - 1 ? 0 : stage_index + 1;
                        pipeline_phase ^= stage_index == 0;
                    }
                }
            }
        } else if constexpr (kSharedQuant) {
            if (warp >= kMathWarps + 4) {
                const uint32_t qtid = tid - kMathThreads - 128;
                const uint32_t qgroup = qtid / 128, local = qtid % 128;
                const uint32_t row_in_group = local / kScaleThreads;
                const uint32_t row = group * kRowsPerNGroup + row_in_group;
                const uint32_t within = (local % kScaleThreads) * kVec;
                constexpr uint32_t kVecsPerToken = kHidden / kVec;
                // The global K stream continues across persistent tiles. Track
                // its pair offset to keep each physical slot's quant owner fixed.
                uint32_t ownership_phase = 0;
                for (uint32_t tile = worker; tile < tiles; tile += workers) {
                    const uint32_t token_base = tile * kM, token = token_base + row;
                    const uint32_t base_stage = stage_index, base_phase = pipeline_phase;
                    const uint32_t first = 2 * ((qgroup + kQuantWgs - ownership_phase) % kQuantWgs);
                    stage_index = (base_stage + first) % kStages;
                    pipeline_phase = base_phase ^ (base_stage + first >= kStages);
                    for (uint32_t kb = first; kb < kBlocks; kb += 2 * kQuantWgs) {
                        const uint32_t stage = stage_index, next = (stage + 1) % kStages;
                        full[stage].wait(pipeline_phase);
                        full[next].wait(pipeline_phase ^ (next == 0));
                        const bool valid = row_in_group < kRowsPerNGroup && row < kM && token < tokens;
                        uint4 bits[kVec / 8]{};
                        if (row_in_group < kRowsPerNGroup && row < kM) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kVec / 8; ++i) {
                                const uint32_t logical = within + i * 8;
                                const uint32_t source = ((stage + logical / kK) % kStages) * kM * kK +
                                    ((row * kK + logical % kK) ^ ((row & 7) * 8));
                                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                                    : "=r"(bits[i].x),"=r"(bits[i].y),"=r"(bits[i].z),"=r"(bits[i].w)
                                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sx + source))) : "memory");
                            }
                        }
                        #pragma unroll
                        for (uint32_t i = 0; i < kVec / 8; ++i)
                            asm volatile("" :: "r"(bits[i].x),"r"(bits[i].y),"r"(bits[i].z),"r"(bits[i].w) : "memory");
                        // Pin the shared reads before release, order them against
                        // the next TMA overwrite, then quantize from registers.
                        cute::tma_store_fence();
                        __syncwarp();
                        if (lane == 0) { empty[stage].arrive(); empty[next].arrive(); }
                        const uint32_t col = ((split * kBlocks + kb) * kK + within) / kVec;
                        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(bits);
                        auto paired_max = __floats2bfloat162_rn(0, 0);
                        #pragma unroll
                        for (uint32_t i = 0; i < kVec / 2; ++i)
                            paired_max = __hmax2(paired_max, __habs2(pairs[i]));
                        const float2 maximum = __bfloat1622float2(paired_max);
                        const float amax = math::warp_reduce<kScaleThreads, false>(fmaxf(maximum.x, maximum.y), math::ReduceMax<float>{});
                        const float scale = fmaxf(amax, 1e-10f) / 448.0f;
                        const float inv_scale = 1.0f / scale;
                        uint32_t words[kVec / 4];
                        #pragma unroll
                        for (uint32_t i = 0; i < kVec / 4; ++i) {
                            const float2 lo = __bfloat1622float2(pairs[2 * i]);
                            const float2 hi = __bfloat1622float2(pairs[2 * i + 1]);
                            const auto a = __nv_cvt_float2_to_fp8x2(make_float2(lo.x * inv_scale, lo.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
                            const auto b = __nv_cvt_float2_to_fp8x2(make_float2(hi.x * inv_scale, hi.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
                            words[i] = static_cast<uint32_t>(a) | static_cast<uint32_t>(b) << 16;
                        }
                        if (valid) {
                            #pragma unroll
                            for (uint32_t v = 0; v < kVec / 16; ++v)
                                reinterpret_cast<uint4*>(quant_x)[(static_cast<uint64_t>(token) * kVecsPerToken + col) * (kVec / 16) + v] =
                                    make_uint4(words[v*4], words[v*4+1], words[v*4+2], words[v*4+3]);
                            if (col % kScaleThreads == 0)
                                quant_sf[static_cast<uint64_t>(token) * (kHidden / 128) + col / kScaleThreads] = scale;
                        }
                        pipeline_phase ^= stage + 2 * kQuantWgs >= kStages;
                        stage_index = (stage + 2 * kQuantWgs) % kStages;
                    }
                    stage_index = (base_stage + kBlocks) % kStages;
                    pipeline_phase = base_phase ^ (((base_stage + kBlocks) / kStages) & 1);
                    ownership_phase = (ownership_phase + kBlocks / 2) % kQuantWgs;
                }
                const uint32_t qcta = blockIdx.x * (kQuantWgs * 128) + qtid;
                for (uint64_t slot = static_cast<uint64_t>(tokens) * kTopK + qcta;
                     slot < static_cast<uint64_t>(capacity) * kTopK; slot += gridDim.x * (kQuantWgs * 128)) {
                    ids[slot] = -1; weights[slot] = 0;
                }
            }
        } else if constexpr (kFuse) {
            const uint32_t qtid = tid - kMathThreads - (warp > kTmaWarp ? 32 : 0);
            constexpr uint32_t kVecsPerToken = kHidden / kVec;
            // N and K producers own disjoint activation vectors.
            constexpr uint32_t kStride = kProducers * kQuantThreads;
            constexpr uint32_t kRounds = (kM * kVecsPerToken + kStride - 1) / kStride;
            for (uint32_t tile = worker; tile < tiles; tile += workers) {
                const uint32_t token_base = tile * kM;
                for (uint32_t round = 0; round < kRounds; ++round) {
                    const uint32_t task = producer * kQuantThreads + qtid + round * kStride;
                    const uint32_t row = task / kVecsPerToken, col = task % kVecsPerToken;
                    const uint32_t token = token_base + row;
                    const bool valid = row < kM && token < tokens;
                    uint4 bits[kVec / 8];
                    #pragma unroll
                    for (uint32_t i = 0; i < kVec / 8; ++i) {
                        bits[i] = make_uint4(0, 0, 0, 0);
                        if (valid)
                            bits[i] = reinterpret_cast<const uint4*>(x)[
                                (static_cast<uint64_t>(token) * kVecsPerToken + col) * (kVec / 8) + i];
                    }
                    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(bits);
                    auto paired_max = __floats2bfloat162_rn(0, 0);
                    #pragma unroll
                    for (uint32_t i = 0; i < kVec / 2; ++i)
                        paired_max = __hmax2(paired_max, __habs2(pairs[i]));
                    const float2 maximum = __bfloat1622float2(paired_max);
                    const float amax = math::warp_reduce<kScaleThreads, false>(fmaxf(maximum.x, maximum.y), math::ReduceMax<float>{});
                    const float scale = fmaxf(amax, 1e-10f) / 448.0f;
                    const float inv_scale = 1.0f / scale;
                    uint32_t words[kVec / 4];
                    #pragma unroll
                    for (uint32_t i = 0; i < kVec / 4; ++i) {
                        const float2 lo = __bfloat1622float2(pairs[2 * i]);
                        const float2 hi = __bfloat1622float2(pairs[2 * i + 1]);
                        const auto a = __nv_cvt_float2_to_fp8x2(make_float2(lo.x * inv_scale, lo.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
                        const auto b = __nv_cvt_float2_to_fp8x2(make_float2(hi.x * inv_scale, hi.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
                        words[i] = static_cast<uint32_t>(a) | static_cast<uint32_t>(b) << 16;
                    }
                    if (valid) {
                        #pragma unroll
                        for (uint32_t v = 0; v < kVec / 16; ++v)
                            reinterpret_cast<uint4*>(quant_x)[(static_cast<uint64_t>(token) * kVecsPerToken + col) * (kVec / 16) + v] =
                                make_uint4(words[v*4], words[v*4+1], words[v*4+2], words[v*4+3]);
                        if (col % kScaleThreads == 0)
                            quant_sf[static_cast<uint64_t>(token) * (kHidden / 128) + col / kScaleThreads] = scale;
                    }
                }
            }
            const uint32_t qcta = blockIdx.x * kQuantThreads + qtid;
            for (uint64_t slot = static_cast<uint64_t>(tokens) * kTopK + qcta;
                 slot < static_cast<uint64_t>(capacity) * kTopK; slot += gridDim.x * kQuantThreads) {
                ids[slot] = -1; weights[slot] = 0;
            }
        }
    }
    // Input stages are no longer used: every math WG completed its TMA store,
    // the loader finished issuing, and quantization finished reading X.
    __syncthreads();
    if (warp < kMathWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kEntry>();
    } else {
        cutlass::arch::warpgroup_reg_alloc<kEntry>();
    }
    // This phase starts after every local MMA/quantization task completed.
    // One release/acquire per worker publishes all its disjoint token tiles.
    auto* score_barrier = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(barriers) +
        worker * layout::mega_gate::kScoreBarrierLineBytes);
    if (tid == 0) { ScoreBarrier::arrive(score_barrier); ScoreBarrier::wait(score_barrier); }
    __syncthreads();
    const uint32_t local_tiles = (tiles-worker+workers-1)/workers;
    for (uint32_t local_row = warp*kProducers+producer; local_row < local_tiles*kM;
         local_row += (kThreads/32)*kProducers) {
            const uint32_t tile = worker+(local_row/kM)*workers;
            const uint32_t token_base = tile*kM, row = local_row%kM;
            const uint32_t token = token_base + row;
            if (token >= tokens) continue;
            if (mask != nullptr && not mask[token]) {
                if (lane < kTopK) {
                    ids[token * kTopK + lane] = -1;
                    weights[token * kTopK + lane] = 0;
                }
            } else {
                float scores[kWaves * 4];
                const float* selection_bias = image_mask != nullptr && image_mask[token] ? image_bias : bias;
                #pragma unroll
                for (uint32_t wave = 0; wave < kWaves; ++wave) {
                    const uint32_t expert = lane*(kWaves*4)+wave*4;
                    float4 value{};
                    #pragma unroll
                    for (uint32_t part = 0; part < kSplits; ++part) {
                        const float4 v = *reinterpret_cast<const float4*>(logits +
                            (static_cast<uint64_t>(part) * padded_tokens + token) * kExperts + expert);
                        value.x += v.x; value.y += v.y; value.z += v.z; value.w += v.w;
                    }
                    *reinterpret_cast<float4*>(scores + wave * 4) = value;
                }
                #pragma unroll
                for (uint32_t i = 0; i < kWaves * 4; ++i)
                    DG_TRAP_ONLY_DEVICE_ASSERT(isfinite(scores[i]));
                float value;
                int selected;
                sm90_mega_gate_prefill_detail::route<kScoringType, kWaves, kTopK>(
                    scores, selection_bias, route_values[warp], lane, selected, value);
                gate::store_topk_token<kTopK, false, false>(token, lane, kExperts, 0, 0, scaling,
                    0, 0, nullptr, nullptr, nullptr, ids, nullptr, weights, selected, value);
            }
    }
#else
    DG_DEVICE_ASSERT(false && "SM90 prefill gate requires SM90a");
#endif
}
} // namespace deep_gemm
