#pragma once

#include <torch/torch.h>

#include "../../utils/exception.hpp"
#include <format>
#include <deep_gemm/comm/dynamic_migration.cuh>

namespace deep_gemm {

class SM90MegaMoEPreDispatchRuntime final {
public:
    static constexpr int kVectorElements = 8;
    static constexpr int kMaxThreads = 1024;
    static constexpr int kMaxHidden = kVectorElements * kMaxThreads;

    struct Args {
        int group_size;
        bool use_pdl;
        bool copy_topk;

        const void* x;
        const void* topk_idx;
        const void* topk_weights;
        void*       buf_x;
        void*       buf_x_sf;
        void*       buf_topk_idx;
        void*       buf_topk_weights;
        uint32_t    num_tokens;
        uint32_t    padded_max;
        uint32_t    hidden;
        uint32_t    num_groups;
        uint32_t    top_k;
        float       routed_scaling_factor;

        deep_jit::cuda::LaunchOptions launch_args;
        const comm::MigrationHistogram* histogram = nullptr;
    };

    static std::string generate(const Args& args) {
        const auto code = std::format(R"(
#include <deep_gemm/impls/sm90_mega_moe_pre_dispatch.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_mega_moe_pre_dispatch_kernel<
        {}, {}, {}{}
    >);
}}
)", args.group_size, args.use_pdl, args.copy_topk, args.histogram ? ", true" : "");
        return args.histogram ? "#define DG_SM90_MIGRATION_HIST 1\n" + code : code;
    }

    static void launch(const std::shared_ptr<deep_jit::cuda::Kernel>& kernel, const Args& args) {
        if (args.histogram) {
            jit->launch(kernel, args.launch_args, args.x, args.topk_idx, args.topk_weights,
                        args.buf_x, args.buf_x_sf, args.buf_topk_idx, args.buf_topk_weights,
                        args.num_tokens, args.padded_max, args.hidden, args.num_groups,
                        args.top_k, args.routed_scaling_factor, *args.histogram);
            return;
        }
        jit->launch(kernel, args.launch_args,
            args.x, args.topk_idx, args.topk_weights,
            args.buf_x, args.buf_x_sf, args.buf_topk_idx, args.buf_topk_weights,
            args.num_tokens, args.padded_max, args.hidden, args.num_groups,
            args.top_k, args.routed_scaling_factor);
    }
};

static void sm90_mega_moe_pre_dispatch(
    const torch::Tensor& x,
    const torch::Tensor& topk_idx,
    const torch::Tensor& topk_weights,
    const torch::Tensor& buf_x,
    const torch::Tensor& buf_x_sf,
    const torch::Tensor& buf_topk_idx,
    const torch::Tensor& buf_topk_weights,
    const int& num_tokens,
    const int& group_size,
    const float& routed_scaling_factor,
    const comm::MigrationHistogram* histogram = nullptr) {
    DG_HOST_ASSERT(group_size == 128);
    DG_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(x.is_contiguous());
    const bool copy_topk = topk_idx.scalar_type() == torch::kInt32;
    if (not copy_topk) {
        // A gate may write directly to the first num_tokens rows of both routing buffers.
        DG_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64 and
                       topk_idx.const_data_ptr() == buf_topk_idx.const_data_ptr() and
                       topk_weights.const_data_ptr() == buf_topk_weights.const_data_ptr() and
                       routed_scaling_factor == 1.0f);
    }
    DG_HOST_ASSERT(topk_weights.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(topk_idx.is_contiguous() && topk_weights.is_contiguous());
    DG_HOST_ASSERT(x.dim() == 2 && topk_idx.dim() == 2 && topk_weights.dim() == 2);
    DG_HOST_ASSERT(buf_x.dim() == 2 && buf_x_sf.dim() == 2);
    DG_HOST_ASSERT(buf_topk_idx.dim() == 2 && buf_topk_weights.dim() == 2);
    DG_HOST_ASSERT(buf_x.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(buf_x_sf.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(buf_topk_idx.scalar_type() == torch::kInt64);
    DG_HOST_ASSERT(buf_topk_weights.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(buf_x.is_contiguous() && buf_x_sf.is_contiguous());

    const auto m = static_cast<int>(x.size(0));
    const auto hidden = static_cast<int>(x.size(1));
    const auto top_k = static_cast<int>(topk_idx.size(1));
    const auto padded_max = static_cast<int>(buf_x.size(0));

    DG_HOST_ASSERT(num_tokens == m);
    DG_HOST_ASSERT(num_tokens <= padded_max);
    DG_HOST_ASSERT(static_cast<int>(topk_idx.size(0)) == m);
    DG_HOST_ASSERT(static_cast<int>(topk_weights.size(0)) == m);
    DG_HOST_ASSERT(static_cast<int>(topk_weights.size(1)) == top_k);
    DG_HOST_ASSERT(static_cast<int>(buf_x.size(1)) == hidden);
    DG_HOST_ASSERT(static_cast<int>(buf_topk_idx.size(0)) == padded_max);
    DG_HOST_ASSERT(static_cast<int>(buf_topk_idx.size(1)) == top_k);
    DG_HOST_ASSERT(static_cast<int>(buf_topk_weights.size(0)) == padded_max);
    DG_HOST_ASSERT(static_cast<int>(buf_topk_weights.size(1)) == top_k);

    DG_HOST_ASSERT(hidden % group_size == 0);
    const auto num_groups = hidden / group_size;
    DG_HOST_ASSERT(static_cast<int>(buf_x_sf.size(0)) == padded_max);
    DG_HOST_ASSERT(static_cast<int>(buf_x_sf.size(1)) == num_groups);
    DG_HOST_ASSERT(hidden % SM90MegaMoEPreDispatchRuntime::kVectorElements == 0);
    const auto num_threads = hidden / SM90MegaMoEPreDispatchRuntime::kVectorElements;
    DG_HOST_ASSERT(num_threads <= SM90MegaMoEPreDispatchRuntime::kMaxThreads);
    DG_HOST_ASSERT(num_threads >= top_k);

    const auto pad_slots = (padded_max - num_tokens) * top_k;
    const auto num_pad_blocks = pad_slots == 0 ? 0
        : (pad_slots + num_threads - 1) / num_threads;
    const int num_total_blocks = std::max(histogram ? 1 : 0, num_tokens + num_pad_blocks);
    if (num_total_blocks == 0) return;

    const bool use_pdl = !histogram && *jit->default_launch_options.enable_pdl;
    SM90MegaMoEPreDispatchRuntime::Args args = {
        .group_size = group_size,
        .use_pdl = use_pdl,
        .copy_topk = copy_topk,
        .x = x.const_data_ptr(),
        .topk_idx = copy_topk ? topk_idx.const_data_ptr() : nullptr,
        .topk_weights = copy_topk ? topk_weights.const_data_ptr() : nullptr,
        .buf_x = buf_x.data_ptr(),
        .buf_x_sf = buf_x_sf.data_ptr(),
        .buf_topk_idx = buf_topk_idx.data_ptr(),
        .buf_topk_weights = buf_topk_weights.data_ptr(),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .padded_max = static_cast<uint32_t>(padded_max),
        .hidden = static_cast<uint32_t>(hidden),
        .num_groups = static_cast<uint32_t>(num_groups),
        .top_k = static_cast<uint32_t>(top_k),
        .routed_scaling_factor = routed_scaling_factor,
        .launch_args = make_launch_options(num_total_blocks, num_threads, /*smem_size=*/0,
                                  /*cluster_dim=*/1, /*enable_pdl=*/use_pdl),
        .histogram = histogram
    };

    const auto code = SM90MegaMoEPreDispatchRuntime::generate(args);
    const auto kernel = jit->compile(histogram ? "sm90_mega_moe_pre_dispatch_hist" : "sm90_mega_moe_pre_dispatch", code);
    SM90MegaMoEPreDispatchRuntime::launch(kernel, args);
}

} // namespace deep_gemm
