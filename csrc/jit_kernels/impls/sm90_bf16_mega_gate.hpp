#pragma once

#include <algorithm>
#include <format>

#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <deep_gemm/layout/mega_gate.cuh>

#include "../../runtime/jit.hpp"
#include "../../runtime/runtime.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

struct SM90BF16MegaGateConfig {
    int block_tokens;
    int block_experts;
    int num_expert_groups;
    int num_split_k;
    int num_stages;
    int stages_per_merge;
    int num_threads;
    int num_ctas;
    int cluster_ctas;
    bool persistent;
    bool swap_operands;
};

static SM90BF16MegaGateConfig get_sm90_bf16_mega_gate_config(
        const int num_tokens, const int hidden, const int num_routed_experts, const int num_sms) {
    constexpr int kAlignment = layout::mega_gate::kExpertAlignment;
    constexpr int kBlockK = layout::mega_gate::BLOCK_K;
    constexpr int kMmaM = layout::mega_gate::kSm90BlockTokens; // WGMMA M64
    const int aligned_experts = align(num_routed_experts, kAlignment);
    const bool is_v41_flash_gate = hidden == 5120 and num_routed_experts == 384;
    const bool deterministic = heuristics_runtime->get_deterministic_algorithms();
    constexpr int kMinTokenTile = layout::mega_gate::kNumMinBlockTokens;
    using Registers = layout::mega_gate::Sm90RegisterBudget;
    constexpr int kWarpgroupThreads = Registers::kWarpgroupThreads;
    constexpr int kDecodeRouterGroups =
        (Registers::kRegistersPerSm / kWarpgroupThreads - Registers::kMma - Registers::kTma) / Registers::kRouter;
    constexpr int kDecodeThreads = (2 + kDecodeRouterGroups) * kWarpgroupThreads;
    const auto select_split_k = [&](const int expert_groups, const int max_splits) {
        int selected = 1;
        for (int split = 1; split <= max_splits; split *= 2) {
            const int producers = expert_groups * split;
            if (hidden % (kBlockK * split) == 0 and producers <= num_sms and
                producers < static_cast<int>(layout::mega_gate::kSm90NumMaxLogicalCtas))
                selected = split;
        }
        return selected;
    };
    const int decode_expert_groups = aligned_experts / kMmaM;
    int decode_splits = select_split_k(decode_expert_groups, 8);
    int max_decode_tile = kMinTokenTile;
    while (max_decode_tile * 2 <= static_cast<int>(Registers::kMaxMmaN) and
           max_decode_tile + Registers::kMmaOperandRegisters <= Registers::entry(kDecodeThreads) and
           max_decode_tile <= static_cast<int>(Registers::kMma))
        max_decode_tile *= 2;
    const int decode_workers = std::max(1, num_sms / (decode_expert_groups * decode_splits));
    int decode_tile = align(ceil_div(num_tokens, decode_workers), kMinTokenTile);
    // Admit aligned small projections by their register, K-partition and SM
    // budgets. Draft expert counts need the same swapped pipeline as target routing.
    const bool can_persist = not deterministic and num_sms >= 128 and
        hidden % (2 * kBlockK) == 0 and num_routed_experts == aligned_experts and
        decode_expert_groups * decode_splits <= num_sms and
        decode_expert_groups * decode_splits < static_cast<int>(layout::mega_gate::kSm90NumMaxLogicalCtas);
    bool swap_operands = can_persist and decode_tile <= max_decode_tile;
    // Keep the existing prefill family; other shapes enter only when every
    // swapped token tile fits one worker iteration.
    const bool persistent = can_persist and (is_v41_flash_gate or swap_operands);
    int block_tokens, block_experts, num_threads, num_ctas;
    int num_split_k = 1, cluster_ctas = 1, stages_per_merge = 1;
    if (persistent) {
        if (swap_operands) {
            // Trade worker count for a shorter K reduction only while the
            // enlarged swapped tile still fits the register and SM budgets.
            const int expert_groups = aligned_experts / kMmaM;
            const int split_limit = select_split_k(expert_groups, num_sms / expert_groups);
            for (int split = decode_splits * 2; split <= split_limit; split *= 2) {
                const int workers = num_sms / (expert_groups * split);
                const int tile = align(ceil_div(num_tokens, workers), kMinTokenTile);
                const bool removes_padding = tile * ceil_div(num_tokens, tile) <
                                             decode_tile * ceil_div(num_tokens, decode_tile);
                // Keep narrow MMA tiles unless a wider tile removes padded rows.
                if (tile <= max_decode_tile and (tile <= kMmaM or removes_padding)) {
                    decode_splits = split;
                    decode_tile = tile;
                }
            }
        }
        if (swap_operands) {
            const int expert_groups = aligned_experts / kMmaM;
            const int workers = num_sms / (expert_groups * decode_splits);
            // Fill spare SM slots without changing token geometry or reducing
            // the number of independent token workers.
            if (workers > 1) {
                const int split_limit = num_sms / (expert_groups * workers);
                for (int split = decode_splits + 1; split <= split_limit; ++split)
                    if (hidden % (kBlockK * split) == 0 and
                        num_sms / (expert_groups * split) == workers)
                        decode_splits = split;
            }
        }
        block_tokens = swap_operands ? decode_tile : kMmaM;
        const int num_token_blocks = ceil_div(num_tokens, block_tokens);
        block_experts = swap_operands ? kMmaM : kAlignment;
        constexpr int kMaxPrefillSplits = 2;
        if (not swap_operands) {
            // Estimate critical-worker work in N64 units, not hardware CTA waves.
            const auto critical_worker_tiles = [&](const int experts) {
                const int workers = num_sms / (aligned_experts / experts * kMaxPrefillSplits);
                return ceil_div(num_token_blocks, workers) * (experts / kMmaM);
            };
            // Prefer fewer activation replicas without increasing that work estimate.
            if (critical_worker_tiles(192) <= critical_worker_tiles(block_experts))
                block_experts = 192;
        }
        num_split_k = swap_operands ? decode_splits :
                      select_split_k(aligned_experts / block_experts, kMaxPrefillSplits);
        const int producers = aligned_experts / block_experts * num_split_k;
        if (swap_operands) {
            num_threads = kDecodeThreads;
        } else {
            // Reserve one warpgroup each for MMA/TMA; size routing by rows per worker.
            constexpr int kMaxRouterWarpgroups = 6;
            const int router_warpgroups = std::min(ceil_div(block_tokens, 4 * producers), kMaxRouterWarpgroups);
            num_threads = (2 + router_warpgroups) * kWarpgroupThreads;
        }
        // Budget one resident CTA per SM; every worker owns all of its producer CTAs.
        const int max_workers = std::min(num_token_blocks, num_sms / producers);
        // Use the fewest workers preserving the minimum number of persistent iterations.
        const int iterations = ceil_div(num_token_blocks, max_workers);
        const int num_workers = ceil_div(num_token_blocks, iterations);
        num_ctas = num_workers * producers;
    } else {
        block_tokens = kMmaM;
        const int num_token_blocks = ceil_div(num_tokens, block_tokens);
        const int cluster_slots = ceil_div(num_token_blocks, num_sms) * num_sms;
        cluster_ctas = is_v41_flash_gate and not deterministic and num_tokens >= 8192 and num_sms >= 2 and
                       num_token_blocks * 5 >= cluster_slots * 4 ? 2 : 1;
        block_experts = cluster_ctas > 1 ? aligned_experts / cluster_ctas : num_tokens < 16 ? 32 :
                        num_tokens <= 64 ? 16 : num_tokens < 1024 ? 64 : 128;
        const int num_tiles = num_token_blocks * (aligned_experts / block_experts);
        const bool extra_decode_splits = is_v41_flash_gate and not deterministic and num_token_blocks == 1 and
                                        num_tokens > kMinTokenTile and num_tiles * 4 <= num_sms;
        const int max_splits = extra_decode_splits ? 4 : num_tokens < 16 ? 8 : num_tokens <= 1024 ? 2 : 1;
        num_threads = extra_decode_splits ? 1024 : num_tokens < 16 or num_tokens > 1024 ? 256 :
                      num_tokens < 1024 ? 512 : 384;
        if (not deterministic) {
            while (num_split_k < max_splits and num_tiles * num_split_k * 2 <= num_sms and
                   hidden % (2 * kBlockK * num_split_k) == 0)
                num_split_k *= 2;
        }
        stages_per_merge = not (is_v41_flash_gate and num_tokens >= 4096) and
                           hidden % (2 * kBlockK * num_split_k) == 0 ? 2 : 1;
        num_ctas = num_tiles * num_split_k;
    }
    const int num_expert_groups = aligned_experts / block_experts; // prefill 384/192=2 decode 384/64=6
    const int bytes_per_stage = (block_tokens + block_experts) * stages_per_merge *
                                kBlockK * sizeof(cutlass::bfloat16_t); // p (64+192)*64*2=32768, d (16+64)*64*2=10240
    // Swapped projections benefit from a shallower ring's lower setup and shared-memory cost.
    const int persistent_stage_limit = swap_operands ? 5 : 12;
    const int num_stages = persistent ? std::min(persistent_stage_limit, 200 * 1024 / bytes_per_stage) :
        cluster_ctas == 2 ? 3 : stages_per_merge == 1 ? 4 : block_experts <= 64 ? 3 : 2;
    DG_HOST_ASSERT(num_stages >= 2 and num_stages <= 16 and bytes_per_stage * num_stages <= 200 * 1024);
    const int producers = num_expert_groups * num_split_k;
    DG_HOST_ASSERT(cluster_ctas <= num_sms);
    DG_HOST_ASSERT(not persistent or producers <= num_sms);
    DG_HOST_ASSERT(not persistent or producers < static_cast<int>(layout::mega_gate::kSm90NumMaxLogicalCtas));
    return {block_tokens, block_experts, num_expert_groups, num_split_k, num_stages,
            stages_per_merge, num_threads, num_ctas, cluster_ctas, persistent, swap_operands};
}

static void sm90_bf16_mega_gate(
        const torch::Tensor& x, const torch::Tensor& weight,
        const std::optional<torch::Tensor>& bias, const std::optional<torch::Tensor>& image_bias,
        const std::optional<torch::Tensor>& image_token_mask, const std::optional<torch::Tensor>& mask,
        const std::optional<torch::Tensor>& fix_routing_mask, const std::optional<torch::Tensor>& to_physical_map,
        const std::optional<torch::Tensor>& logical_count, const torch::Tensor& topk_idx,
        const std::optional<torch::Tensor>& unmapped_topk_idx, const torch::Tensor& topk_weights,
        const std::optional<torch::Tensor>& force_random, const int num_tokens, const int hidden,
        const int num_routed_experts, const int num_topk, const int num_shared_experts,
        const float routed_scaling_factor, const int ep_rank, const int scoring_type,
        const SM90BF16MegaGateConfig& config, const torch::Tensor& scratch, const torch::Tensor& score_barriers,
        const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& pre_dispatch_out = std::nullopt) {
    constexpr int kBlockK = layout::mega_gate::BLOCK_K;
    constexpr int kAlignment = layout::mega_gate::kExpertAlignment;
    const int aligned_experts = align(num_routed_experts, kAlignment);
    const auto tensor_map_x =
        make_tma_a_desc(cute::UMMA::Major::K, x, num_tokens, hidden, config.block_tokens, kBlockK, hidden, 1, 128);
    const auto tensor_map_weight =
        make_tma_b_desc(cute::UMMA::Major::K, weight, num_routed_experts, hidden, config.block_experts, kBlockK, hidden, 1, 128);
    const bool score_on_store = config.num_split_k == 1 and (bias.has_value() or image_bias.has_value());
    // The benchmark owns this buffer and keeps it alive until the eager launch completes.
    uint64_t* trace_buffer = nullptr;
    int trace_cta = -1;
    if (const auto value = deep_jit::get_env<std::string>("DG_SM90_MEGA_GATE_TRACE_PTR"); not value.empty())
        trace_buffer = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(std::stoull(value)));
    if (trace_buffer != nullptr) {
        trace_cta = deep_jit::get_env<int>("DG_SM90_MEGA_GATE_TRACE_CTA", -1);
        DG_HOST_ASSERT(trace_cta >= -1 and trace_cta < config.num_ctas);
        DG_HOST_ASSERT(c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None);
    }
    const bool trace = trace_buffer != nullptr;
    const bool fuse_pre_dispatch = pre_dispatch_out.has_value() and config.persistent and config.swap_operands;
    const int smem = config.num_stages * (config.block_tokens + config.block_experts) * config.stages_per_merge *
                     kBlockK * sizeof(cutlass::bfloat16_t);
    const auto kernel = jit->compile("sm90_bf16_mega_gate", std::format(R"(
#include <deep_gemm/impls/sm90_bf16_mega_gate.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_bf16_mega_gate_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}};
)", aligned_experts, config.block_tokens, config.block_experts, config.num_split_k,
        config.num_stages, config.stages_per_merge, num_topk, scoring_type, config.num_threads, score_on_store,
        unmapped_topk_idx.has_value(), to_physical_map.has_value(), trace, config.cluster_ctas, config.persistent,
        config.swap_operands, fuse_pre_dispatch));

    jit->launch(
        kernel, {
            .num_smem_bytes = smem,
            .grid_dim = dim3(config.num_ctas, 1, 1),
            .block_dim = dim3(config.num_threads, 1, 1),
            .cluster_dim = dim3(config.cluster_ctas, 1, 1),
        },
        tensor_map_x, tensor_map_weight, bias ? bias->data_ptr() : nullptr,
        image_bias ? image_bias->data_ptr() : nullptr, image_token_mask ? image_token_mask->data_ptr() : nullptr,
        mask ? mask->data_ptr() : nullptr, to_physical_map ? to_physical_map->data_ptr() : nullptr,
        logical_count ? logical_count->data_ptr() : nullptr, topk_idx.data_ptr(),
        unmapped_topk_idx ? unmapped_topk_idx->data_ptr() : nullptr, topk_weights.data_ptr(),
        scratch.data_ptr(), score_barriers.defined() ? score_barriers.data_ptr() : nullptr, static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>(hidden), static_cast<uint32_t>(num_routed_experts), static_cast<uint32_t>(num_shared_experts),
        to_physical_map ? static_cast<uint32_t>(to_physical_map->size(1)) : 0u,
        routed_scaling_factor, ep_rank, unmapped_topk_idx ? unmapped_topk_idx->stride(0) : int64_t{0},
        fix_routing_mask ? fix_routing_mask->data_ptr() : nullptr, force_random ? force_random->data_ptr() : nullptr,
        trace ? trace_buffer : nullptr, trace_cta, x.const_data_ptr(),
        fuse_pre_dispatch ? std::get<0>(*pre_dispatch_out).data_ptr() : nullptr,
        fuse_pre_dispatch ? std::get<1>(*pre_dispatch_out).data_ptr() : nullptr,
        fuse_pre_dispatch ? static_cast<uint32_t>(std::get<0>(*pre_dispatch_out).size(0)) : 0u);
}

} // namespace deep_gemm
