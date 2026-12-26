#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <c10/cuda/CUDAGraphsC10Utils.h>

#include "../utils/compatibility.hpp"
#include "../runtime/runtime.hpp"
#include "../jit_kernels/impls/sm90_bf16_mega_gate.hpp"
#include "../jit_kernels/impls/sm90_bf16_mega_gate_prefill.hpp"
#include "../jit_kernels/impls/sm90_mega_moe_pre_dispatch.hpp"
#include "../jit_kernels/impls/sm100_bf16_mega_gate.hpp"
#include "../utils/layout.hpp"

namespace deep_gemm::mega_gate {

struct CapturedBarriers {
    std::array<torch::Tensor, 2> buffers;
    // Earlier nodes still reference allocations retired by a later capture call.
    std::vector<torch::Tensor> retired;
};

struct CapturedBarrierOwner {
    std::shared_ptr<CapturedBarriers> barriers;
    CapturedBarrierOwner* next = nullptr;
};

struct DeferredBarrierReleases {
    std::mutex mutex;
    CapturedBarrierOwner* pending = nullptr;
};

static DeferredBarrierReleases& deferred_barrier_releases() {
    // CUDA may invoke graph destructors during process teardown. Keep this
    // host-only queue alive; remaining owners can safely outlive the allocator.
    static auto* releases = new DeferredBarrierReleases;
    return *releases;
}

static void defer_barrier_release(void* pointer) {
    auto* owner = static_cast<CapturedBarrierOwner*>(pointer);
    auto& releases = deferred_barrier_releases();
    const std::lock_guard lock(releases.mutex);
    // The callback only links a preallocated owner: no allocation or CUDA calls.
    owner->next = releases.pending;
    releases.pending = owner;
}

static void drain_barrier_releases() {
    auto& releases = deferred_barrier_releases();
    CapturedBarrierOwner* pending;
    {
        const std::lock_guard lock(releases.mutex);
        pending = std::exchange(releases.pending, nullptr);
    }
    while (pending != nullptr) {
        auto* owner = pending;
        pending = owner->next;
        // Tensor destruction runs on the calling host thread, outside the lock.
        delete owner;
    }
}

static int get_scoring_type(const std::string& scoring_func) {
    if (scoring_func == "sigmoid")
        return static_cast<int>(mega_gate_layout::ScoringType::Sigmoid);
    if (scoring_func == "sqrtsoftplus")
        return static_cast<int>(mega_gate_layout::ScoringType::SqrtSoftplus);
    if (scoring_func == "identity")
        return static_cast<int>(mega_gate_layout::ScoringType::Identity);
    DG_HOST_UNREACHABLE("Unsupported MoE scoring function");
}

static torch::Tensor get_score_barriers(const torch::TensorOptions& options, const int required_blocks,
                                       const bool grid_epoch = true) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    DG_HOST_ASSERT(options.device() == stream.device());
    const auto capture_status = c10::cuda::currentStreamCaptureStatusMayInitCtx();
    // Avoid freeing a retired graph pool while another capture is active.
    if (capture_status == c10::cuda::CaptureStatus::None)
        drain_barrier_releases();
    static std::mutex mutex;
    // Epoch barriers retain their grid ID. Counter barriers return to zero.
    static std::unordered_map<c10::cuda::CUDAStream, std::array<torch::Tensor, 2>> score_barriers_by_stream;
    const std::lock_guard lock(mutex);
    // Captured kernels may replay on another stream. Even after an eager warmup,
    // independent captures must not share mutable score-barrier state.
    if (capture_status == c10::cuda::CaptureStatus::Active) {
        // Different recording streams can form parallel branches of one graph.
        using CaptureKey = std::tuple<int, unsigned long long, uintptr_t>;
        static std::map<CaptureKey, std::weak_ptr<CapturedBarriers>> captures;
        cudaStreamCaptureStatus status;
        unsigned long long capture_id;
        cudaGraph_t graph;
#if CUDART_VERSION >= 13000
        DG_CUDA_RUNTIME_CHECK(cudaStreamGetCaptureInfo(stream.stream(), &status, &capture_id, &graph));
#else
        DG_CUDA_RUNTIME_CHECK(cudaStreamGetCaptureInfo_v2(stream.stream(), &status, &capture_id,
                                                        &graph, nullptr, nullptr));
#endif
        DG_HOST_ASSERT(status == cudaStreamCaptureStatusActive);
        DG_HOST_ASSERT(required_blocks > 0 and
                       required_blocks <= static_cast<int>(mega_gate_layout::kNumMaxTokenBlocks));
        const auto key = CaptureKey{stream.device_index(), capture_id, reinterpret_cast<uintptr_t>(stream.stream())};
        auto captured = captures[key].lock();
        if (not captured) {
            for (auto it = captures.begin(); it != captures.end();) {
                if (it->second.expired()) it = captures.erase(it);
                else ++it;
            }
            captured = std::make_shared<CapturedBarriers>();
            auto owner = std::make_unique<CapturedBarrierOwner>(CapturedBarrierOwner{captured});
            // Initialize the process-lifetime queue on this host thread, not
            // on the first CUDA destructor callback during shutdown.
            deferred_barrier_releases();
            cudaUserObject_t object;
            DG_CUDA_RUNTIME_CHECK(cudaUserObjectCreate(&object, owner.get(), defer_barrier_release,
                                                      1, cudaUserObjectNoDestructorSync));
            owner.release();
            const auto retained = cudaGraphRetainUserObject(graph, object, 1, cudaGraphUserObjectMove);
            if (retained != cudaSuccess) {
                cudaUserObjectRelease(object);
                DG_CUDA_RUNTIME_CHECK(retained);
            }
            captures[key] = captured;
        }
        auto& buffer = captured->buffers[grid_epoch ? 1 : 0];
        if (not buffer.defined() or buffer.size(0) < required_blocks) {
            if (buffer.defined()) captured->retired.push_back(buffer);
            const auto blocks = std::bit_ceil(static_cast<uint32_t>(required_blocks));
            // Initialize once per workspace size in this capture, rather than
            // once per operator invocation recorded in the graph.
            buffer = torch::zeros({blocks, mega_gate_layout::kScoreBarrierLineBytes}, options.dtype(torch::kByte));
        }
        return buffer;
    }
    auto& score_barriers = score_barriers_by_stream[stream][grid_epoch ? 1 : 0];
    if (not score_barriers.defined()) {
        score_barriers = torch::zeros({mega_gate_layout::kNumMaxTokenBlocks, mega_gate_layout::kScoreBarrierLineBytes},
                                      options.dtype(torch::kByte));
    }
    return score_barriers;
}

/**
 * Fuse the BF16 gate GEMM with the MoE top-k gate.
 *
 * Args:
 *     x                              [T,H]               BF16
 *     weight                         [E,H]               BF16
 *     num_topk                       int
 *     use_shared_as_routed           bool
 *     num_shared_experts             int
 *     routed_scaling_factor          float
 *     ep_rank                        int
 *     scoring_func                   "sqrtsoftplus"; SM90 also supports "sigmoid" and "identity"
 *     mask                           [T] bool | None
 *     bias                           [E] FP32 | None
 *     image_bias                     [E] FP32 | None
 *     image_token_mask               [T] bool | None
 *     fix_routing_mask               [T] bool | None
 *     to_physical_map                [E+S, dup] int32 | None
 *     logical_count                  [E+S] int32 | None
 *     unmapped_topk_idx              [T,K] int64 | None
 *     force_random                   [T] bool | None
 *     out                            ([C,K'] int64, [C,K'] FP32) | None; C = T unless pre_dispatch_out is set
 *     pre_dispatch_out               ([C,H] FP8 E4M3, [C,H/128] FP32) | None; SM90, C >= T
 *     kperm64                        bool; requires pre_dispatch_out and matching NVFP4 K64 weights
 *
 * Returns:
 *     (topk_idx, topk_weights)
 *
 * Notes:
 *     S = num_shared_experts when use_shared_as_routed, else 0; K' = K + S.
 *     pre_dispatch_out requires out with C rows and H <= 8192. Active rows are quantized per
 *     128 elements; routing rows [T,C) become (-1,0). Eligible persistent decode and
 *     prefill kernels fuse quantization for the ordinary layout. K64 and other
 *     non-fused paths run pre-dispatch after routing.
 *     The kernel ranks experts on score + bias, while the emitted weights are the
 *     unbiased scores normalized over the top-k sum and scaled by routed_scaling_factor.
 *     unmapped_topk_idx receives the logical top-k indices, and for tokens with fix_routing_mask
 *     set it is also read as the routing to keep (so fix_routing_mask requires it).
 */
static std::tuple<torch::Tensor, torch::Tensor>
bf16_mega_gate(const torch::Tensor& x,
               const torch::Tensor& weight,
               const int& num_topk,
               const bool& use_shared_as_routed,
               const int& num_shared_experts,
               const float& routed_scaling_factor,
               const int& ep_rank,
               const std::string& scoring_func,
               const std::optional<torch::Tensor>& mask,
               const std::optional<torch::Tensor>& bias,
               const std::optional<torch::Tensor>& image_bias,
               const std::optional<torch::Tensor>& image_token_mask,
               const std::optional<torch::Tensor>& fix_routing_mask,
               const std::optional<torch::Tensor>& to_physical_map,
               const std::optional<torch::Tensor>& logical_count,
               const std::optional<torch::Tensor>& unmapped_topk_idx,
               const std::optional<torch::Tensor>& force_random,
               const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& out,
               const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& pre_dispatch_out = std::nullopt,
               bool kperm64 = false) {
    DG_HOST_ASSERT(not kperm64 or pre_dispatch_out.has_value());
    constexpr int kNumMaxRoutedExperts = 512, kNumMaxTopk = 32;
    const auto arch_major = jit->device.get_arch_major();
    const int kHiddenAlignment = arch_major == 9 ? 256 : static_cast<int>(mega_gate_layout::BLOCK_K);
    const auto [num_tokens, hidden] = get_shape<2>(x);
    const auto num_routed_experts = static_cast<int>(weight.size(0));
    DG_HOST_ASSERT(hidden > 0 and hidden % kHiddenAlignment == 0);
    DG_HOST_ASSERT(num_routed_experts <= kNumMaxRoutedExperts and
                   num_routed_experts % static_cast<int>(mega_gate_layout::kNumExpertsPerLaneVector) == 0);

    const auto device = x.device();
    const auto check_dense = [&](const torch::Tensor& tensor, const at::IntArrayRef& shape,
                                 const torch::ScalarType& dtype, const uintptr_t alignment = 1) {
        DG_HOST_ASSERT(tensor.sizes() == shape and tensor.scalar_type() == dtype);
        DG_HOST_ASSERT(tensor.is_contiguous());
        DG_HOST_ASSERT(tensor.device() == device);
        DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignment == 0);
    };
    // TMA descriptors and float4/uint4 accesses need aligned storage offsets.
    constexpr uintptr_t kVectorAlignment = 16;
    // SM100 first copies bias scalars into its aligned shared cache.
    const uintptr_t bias_alignment = arch_major == 9 ? kVectorAlignment : alignof(float);
    check_dense(x, {num_tokens, hidden}, torch::kBFloat16, kVectorAlignment);
    check_dense(weight, {num_routed_experts, hidden}, torch::kBFloat16, kVectorAlignment);

    DG_HOST_ASSERT(num_topk > 0 and num_topk <= num_routed_experts);
    DG_HOST_ASSERT(ep_rank >= 0);
    DG_HOST_ASSERT(std::isfinite(routed_scaling_factor));
    const auto scoring_type = get_scoring_type(scoring_func);

    int effective_num_shared_experts = 0;
    if (use_shared_as_routed) {
        DG_HOST_ASSERT(num_shared_experts == 1 or num_shared_experts == 2);
        DG_HOST_ASSERT(num_topk % num_shared_experts == 0);
        DG_HOST_ASSERT(num_routed_experts % (num_topk / num_shared_experts) == 0);
        effective_num_shared_experts = num_shared_experts;
    }
    const auto num_physical_topk = num_topk + effective_num_shared_experts;
    DG_HOST_ASSERT(num_physical_topk <= kNumMaxTopk);

    if (mask.has_value())
        check_dense(mask.value(), {num_tokens}, torch::kBool);
    if (bias.has_value())
        check_dense(bias.value(), {num_routed_experts}, torch::kFloat, bias_alignment);

    DG_HOST_ASSERT(image_bias.has_value() == image_token_mask.has_value());
    if (image_bias.has_value()) {
        check_dense(image_bias.value(), {num_routed_experts}, torch::kFloat, bias_alignment);
        check_dense(image_token_mask.value(), {num_tokens}, torch::kBool);
    }

    DG_HOST_ASSERT(to_physical_map.has_value() == logical_count.has_value());
    const auto num_logical_experts = num_routed_experts + effective_num_shared_experts;
    if (to_physical_map.has_value()) {
        const auto& physical_map = to_physical_map.value();
        DG_HOST_ASSERT(physical_map.dim() == 2 and physical_map.size(1) > 0);
        check_dense(physical_map, {num_logical_experts, physical_map.size(1)}, torch::kInt);
        check_dense(logical_count.value(), {num_logical_experts}, torch::kInt);
    }

    if (unmapped_topk_idx.has_value()) {
        // Rows may be strided (a view into a wider buffer), the slots are contiguous
        const auto& unmapped = unmapped_topk_idx.value();
        DG_HOST_ASSERT(unmapped.sizes() == at::IntArrayRef({num_tokens, num_topk}) and unmapped.scalar_type() == torch::kInt64);
        DG_HOST_ASSERT(unmapped.stride(1) == 1 and unmapped.device() == device);
    }
    if (fix_routing_mask.has_value()) {
        DG_HOST_ASSERT(unmapped_topk_idx.has_value());
        check_dense(fix_routing_mask.value(), {num_tokens}, torch::kBool);
    }
    if (force_random.has_value())
        check_dense(force_random.value(), {num_tokens}, torch::kBool);

    int64_t capacity = num_tokens;
    if (pre_dispatch_out) {
        DG_HOST_ASSERT(out.has_value() and jit->device.get_arch_major() == 9);
        // All paths must satisfy the separate pre-dispatch fallback's limit,
        // before the gate can modify caller-provided routing outputs.
        DG_HOST_ASSERT(hidden <= SM90MegaMoEPreDispatchRuntime::kMaxHidden);
        const auto& [qx, sf] = *pre_dispatch_out;
        DG_HOST_ASSERT(qx.dim() == 2);
        capacity = qx.size(0);
        DG_HOST_ASSERT(capacity >= num_tokens and capacity <= layout::mega_gate::kNumMaxTokens);
        check_dense(qx, {capacity, hidden}, torch::kFloat8_e4m3fn, kVectorAlignment);
        check_dense(sf, {capacity, hidden / 128}, torch::kFloat32);
    }
    torch::Tensor topk_idx, topk_weights;
    if (out.has_value()) {
        std::tie(topk_idx, topk_weights) = out.value();
        check_dense(topk_idx, {capacity, num_physical_topk}, torch::kInt64);
        check_dense(topk_weights, {capacity, num_physical_topk}, torch::kFloat32);
    } else {
        topk_idx = torch::empty({num_tokens, num_physical_topk}, x.options().dtype(torch::kInt64));
        topk_weights = torch::empty({num_tokens, num_physical_topk}, x.options().dtype(torch::kFloat));
    }

    const auto finish_pre_dispatch = [&] {
        if (pre_dispatch_out) {
            const auto& [qx, sf] = *pre_dispatch_out;
            // FFI empty views have null data pointers; no input indices are read
            // for T=0, so use the ordinary int32 padding path without alias checks.
            const auto active_idx = num_tokens == 0
                ? torch::empty({0, num_physical_topk}, x.options().dtype(torch::kInt32))
                : topk_idx.narrow(0, 0, num_tokens);
            sm90_mega_moe_pre_dispatch(x, active_idx,
                topk_weights.narrow(0, 0, num_tokens), qx, sf, topk_idx, topk_weights,
                num_tokens, 128, 1.0f, kperm64);
        }
    };
    if (num_tokens == 0) {
        finish_pre_dispatch();
        return {topk_idx, topk_weights};
    }
    DG_HOST_ASSERT(num_tokens <= static_cast<int>(layout::mega_gate::kNumMaxTokens));

    DG_HOST_ASSERT(arch_major == 9 or arch_major == 10);
    const auto num_aligned_experts = align(num_routed_experts, static_cast<int>(mega_gate_layout::kExpertAlignment));
    if (arch_major == 9) {
        // Only the standalone quantizer writes K64. Keep the same routing
        // kernel and skip its ordinary-layout activation stores in that case.
        const auto fused_out = kperm64 ? std::nullopt : pre_dispatch_out;
        const auto config = get_sm90_bf16_mega_gate_config(num_tokens, hidden, num_routed_experts, runtime->get_num_sms());
        if (config.persistent and not config.swap_operands and
            effective_num_shared_experts == 0 and num_topk <= layout::mega_gate::Sm90PrefillTile::kMaxTopK and
            not to_physical_map and not fix_routing_mask and not unmapped_topk_idx and not force_random and
            use_sm90_bf16_mega_gate_prefill(num_tokens, hidden, num_routed_experts)) {
            const auto [quant_x, quant_sf] = fused_out.value_or(std::make_tuple(torch::Tensor{}, torch::Tensor{}));
            const auto score_barriers = get_score_barriers(x.options(),
                ceil_div(num_tokens, static_cast<int>(layout::mega_gate::Sm90PrefillTile::kTokens)));
            sm90_bf16_mega_gate_prefill(x, weight, bias, image_bias, image_token_mask, mask,
                topk_idx, topk_weights, quant_x, quant_sf, score_barriers, num_tokens, hidden, num_routed_experts,
                num_topk, scoring_type, routed_scaling_factor);
            if (kperm64)
                finish_pre_dispatch();
            return {topk_idx, topk_weights};
        }
        const auto num_token_blocks = ceil_div(num_tokens, config.block_tokens);
        const auto num_scratch_bytes = mega_gate_layout::SM90Workspace<>::get_num_scratch_bytes(
            num_token_blocks, config.num_split_k, config.block_tokens, num_aligned_experts);
        const auto scratch = torch::empty({static_cast<int64_t>(num_scratch_bytes)}, x.options().dtype(torch::kByte));
        const bool needs_score_barriers = config.cluster_ctas == 1;
        const auto score_barriers = needs_score_barriers
            ? get_score_barriers(x.options(), num_token_blocks, config.persistent) : torch::Tensor{};
        sm90_bf16_mega_gate(x, weight, bias, image_bias, image_token_mask, mask, fix_routing_mask,
                            to_physical_map, logical_count, topk_idx, unmapped_topk_idx, topk_weights,
                            force_random, num_tokens, hidden, num_routed_experts, num_topk,
                            effective_num_shared_experts, routed_scaling_factor, ep_rank, scoring_type,
                            config, scratch, score_barriers, fused_out);
        if (kperm64 or not (config.persistent and config.swap_operands))
            finish_pre_dispatch();
        return {topk_idx, topk_weights};
    }
    DG_HOST_ASSERT(scoring_func == "sqrtsoftplus");
    const auto config = get_mega_gate_config(num_tokens, hidden, num_routed_experts, runtime->get_num_sms(),
                                             bias.has_value() or image_token_mask.has_value());
    const auto num_token_blocks = ceil_div(num_tokens, config.block_tokens);
    const mega_gate_layout::RoutingArgs routing_args = {
        .to_physical_map = to_physical_map ? to_physical_map->data_ptr<int>() : nullptr,
        .logical_count = logical_count ? logical_count->data_ptr<int>() : nullptr,
        .topk_idx = topk_idx.data_ptr<int64_t>(),
        .unmapped_topk_idx = unmapped_topk_idx ? unmapped_topk_idx->data_ptr<int64_t>() : nullptr,
        .topk_weights = topk_weights.data_ptr<float>(),
        .unmapped_topk_idx_stride = unmapped_topk_idx ? unmapped_topk_idx->stride(0) : 0,
        .num_routed_experts = static_cast<uint32_t>(num_routed_experts),
        .num_shared_experts = static_cast<uint32_t>(effective_num_shared_experts),
        .num_duplicate_experts = to_physical_map ? static_cast<uint32_t>(to_physical_map->size(1)) : 0u,
        .rank_idx = static_cast<uint32_t>(ep_rank),
        .routed_scaling_factor = routed_scaling_factor,
    };
    sm100_bf16_mega_gate(x, weight, bias, image_bias, image_token_mask, mask, fix_routing_mask, force_random,
                         routing_args, get_score_barriers(x.options(), num_token_blocks), num_tokens, hidden, num_routed_experts, num_topk);
    return {topk_idx, topk_weights};
}

static std::map<std::string, int64_t> get_bf16_mega_gate_config(const int& num_tokens, const int& hidden,
                                                const int& num_routed_experts, const int& num_topk) {
    DG_HOST_ASSERT(num_tokens > 0 and num_tokens <= static_cast<int>(layout::mega_gate::kNumMaxTokens));
    DG_HOST_ASSERT(hidden > 0 and hidden % 256 == 0);
    DG_HOST_ASSERT(num_routed_experts > 0 and num_routed_experts <= 512 and num_routed_experts % 4 == 0);
    DG_HOST_ASSERT(num_topk > 0 and num_topk <= num_routed_experts and num_topk <= 32);
    const auto num_device_sms = runtime->get_num_sms();
    if (jit->device.get_arch_major() == 9) {
        const auto config = get_sm90_bf16_mega_gate_config(num_tokens, hidden, num_routed_experts, num_device_sms);
        if (config.persistent and not config.swap_operands and
            num_topk <= layout::mega_gate::Sm90PrefillTile::kMaxTopK and
            use_sm90_bf16_mega_gate_prefill(num_tokens, hidden, num_routed_experts)) {
            using Tile = layout::mega_gate::Sm90PrefillTile;
            const auto gate = get_sm90_mega_gate_prefill_config(num_tokens, hidden, num_routed_experts, false);
            const auto fused = get_sm90_mega_gate_prefill_config(num_tokens, hidden, num_routed_experts, true);
            // Plain routing selects this kernel. Remap/shared/random API cases
            // still use the general projection configuration below.
            return {{"block_tokens", Tile::kTokens}, {"block_experts", Tile::kExperts},
                    {"num_stages", gate.stages}, {"stages_per_merge", 1},
                    {"num_workers", gate.workers}, {"num_mma_ctas", 1},
                    {"num_split_k", gate.splits}, {"num_expert_groups", gate.groups},
                    {"num_math_warpgroups", Tile::kMathWarpgroups},
                    {"num_gate_warpgroups", gate.threads / 128},
                    {"num_router_warps", gate.threads / 32}, {"num_cluster_ctas", 1},
                    {"num_threads", gate.threads}, {"num_ctas", gate.workers * gate.groups * gate.splits},
                    {"persistent", true}, {"global_persistent", true}, {"swap_operands", false},
                    {"prefill_handoff", true}, {"prefill_single_kernel", true},
                    {"fused_num_threads", fused.threads}, {"fused_num_router_warps", fused.threads / 32},
                    {"fused_num_stages", fused.stages},
                    {"fused_shared_quantization", fused.shared_quant},
                    {"fused_num_quant_warps", fused.quant_warpgroups * 4 + (fused.shared_quant ? 0 : 3)},
                    {"fused_math_registers", fused.math_registers},
                    {"fused_loader_registers", fused.loader_registers},
                    {"fused_quant_registers", fused.other_registers},
                    {"num_sms", gate.workers * gate.groups * gate.splits}};
        }
        const int router_threads = config.persistent ? config.num_threads - 256 : config.num_threads;
        return {{"block_tokens", config.block_tokens}, {"block_experts", config.block_experts},
                {"num_stages", config.num_stages}, {"stages_per_merge", config.stages_per_merge},
                {"num_workers", config.persistent ? config.num_ctas /
                    (config.num_expert_groups * config.num_split_k) : 0}, {"num_mma_ctas", 1},
                {"num_split_k", config.num_split_k}, {"num_expert_groups", config.num_expert_groups},
                {"num_gate_warpgroups", ceil_div(router_threads, 128)},
                {"num_router_warps", router_threads / 32},
                {"num_cluster_ctas", config.cluster_ctas},
                {"num_threads", config.num_threads},
                {"num_ctas", config.num_ctas},
                {"persistent", config.persistent},
                {"global_persistent", config.persistent and config.cluster_ctas == 1},
                {"swap_operands", config.swap_operands},
                {"prefill_handoff", false},
                {"num_sms", std::min(num_device_sms, config.num_ctas)}};
    }
    const auto config = get_mega_gate_config(num_tokens, hidden, num_routed_experts, num_device_sms, true);
    std::map<std::string, int64_t> result;
    result["block_tokens"] = config.block_tokens;
    result["num_mma_ctas"] = config.num_mma_ctas;
    result["num_split_k"] = config.num_split_k;
    result["num_expert_groups"] = config.num_expert_groups;
    result["num_gate_warpgroups"] = config.num_gate_threads / 128;
    result["num_sms"] = config.num_launch_sms;
    return result;
}

#if !defined(DG_USE_TVM_FFI) && !defined(DG_USE_TORCH_LIBRARY)
static void register_apis(pybind11::module_& m) {
    m.def("get_bf16_mega_gate_config", &get_bf16_mega_gate_config,
          py::arg("num_tokens"), py::arg("hidden"),
          py::arg("num_routed_experts"), py::arg("num_topk"));
    m.def("bf16_mega_gate", &bf16_mega_gate,
          py::arg("x"), py::arg("weight"), py::arg("num_topk"),
          py::arg("use_shared_as_routed"), py::arg("num_shared_experts"),
          py::arg("routed_scaling_factor"), py::arg("ep_rank"),
          py::arg("scoring_func") = "sqrtsoftplus",
          py::arg("mask") = std::nullopt,
          py::arg("bias") = std::nullopt,
          py::arg("image_bias") = std::nullopt,
          py::arg("image_token_mask") = std::nullopt,
          py::arg("fix_routing_mask") = std::nullopt,
          py::arg("to_physical_map") = std::nullopt,
          py::arg("logical_count") = std::nullopt,
          py::arg("unmapped_topk_idx") = std::nullopt,
          py::arg("force_random") = std::nullopt,
          py::arg("out") = std::nullopt, py::arg("pre_dispatch_out") = std::nullopt,
          py::arg("kperm64") = false);
}

#endif

} // namespace deep_gemm::mega_gate
