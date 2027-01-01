#pragma once

#include "../jit_kernels/impls/sm90_mega_moe_pre_dispatch.hpp"
#include <c10/cuda/CUDAGuard.h>

namespace deep_gemm::sm90_migration {

inline void check(const at::Tensor& x, const at::Device& device, at::ScalarType dtype, at::IntArrayRef shape) {
    DG_HOST_ASSERT(x.is_cuda() && x.device() == device && x.is_contiguous() &&
                   x.scalar_type() == dtype && x.sizes().equals(shape));
}

inline void pre_dispatch(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
                         const at::Tensor& out_x, const at::Tensor& out_sf, const at::Tensor& out_ids,
                         const at::Tensor& out_weights, int64_t tokens, int64_t group_size, double scale,
                         const at::Tensor& local) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto experts = local.numel();
    DG_HOST_ASSERT(experts > 0 && experts <= 2048);
    for (const auto* t : {&ids, &weights, &out_x, &out_sf, &out_ids, &out_weights})
        DG_HOST_ASSERT(t->device() == x.device() && t->is_contiguous());
    check(local, x.device(), at::kInt, {experts});
    const comm::MigrationHistogram h{local.data_ptr<int>(), static_cast<int>(experts)};
    sm90_mega_moe_pre_dispatch(x, ids, weights, out_x, out_sf, out_ids, out_weights,
                               tokens, group_size, scale, &h);
}

inline void plan(const at::Tensor& hist, const at::Tensor& ready, const at::Tensor& local,
                 const at::Tensor& epoch, const at::Tensor& fast,
                 const at::Tensor& cuts, const at::Tensor& recv, const at::Tensor& meta,
                 const at::Tensor& sent, const std::optional<at::Tensor>& scales,
                 const std::optional<at::Tensor>& borrowed, at::IntArrayRef hist_ptrs,
                 at::IntArrayRef ready_ptrs, int64_t rank, int64_t block_m, int64_t q) {
    const auto dev = hist.device();
    const c10::cuda::CUDAGuard guard(dev);
    const int ranks = hist.size(1), experts = hist.size(2);
    DG_HOST_ASSERT(ranks >= 2 && ranks <= 16 && rank >= 0 && rank < ranks);
    DG_HOST_ASSERT(experts > 0 && experts % ranks == 0 && experts <= 2048);
    DG_HOST_ASSERT((block_m == 64 || block_m == 128) && (q == 2 || q == 4));
    check(hist, dev, at::kInt, {2, ranks, experts});
    check(ready, dev, at::kUInt32, {2, ranks});
    check(local, dev, at::kInt, {experts});
    DG_HOST_ASSERT(hist_ptrs.size() == ranks && ready_ptrs.size() == ranks &&
                   reinterpret_cast<uintptr_t>(local.data_ptr()) % 16 == 0);
    comm::MigrationPeers peers{};
    for (int i = 0; i < ranks; ++i) {
        DG_HOST_ASSERT(hist_ptrs[i] && ready_ptrs[i] && !(hist_ptrs[i] % 16) && !(ready_ptrs[i] % 4));
        peers.hist[i] = reinterpret_cast<int*>(hist_ptrs[i]);
        peers.ready[i] = reinterpret_cast<uint32_t*>(ready_ptrs[i]);
    }
    DG_HOST_ASSERT(peers.hist[rank] == hist.data_ptr() && peers.ready[rank] == ready.data_ptr());
    check(epoch, dev, at::kUInt32, {1});
    check(fast, dev, at::kInt, {experts});
    check(cuts, dev, at::kInt, {experts, ranks, 3});
    check(recv, dev, at::kUInt64, {2, ranks, experts / ranks + q});
    check(meta, dev, at::kInt, {2 + 3 * ranks * q});
    check(sent, dev, at::kUInt32, {ranks * q});
    DG_HOST_ASSERT(scales.has_value() == borrowed.has_value());
    if (scales) {
        check(*scales, dev, at::kFloat, {experts, 2});
        check(*borrowed, dev, at::kFloat, {2, 2, q});
    }
    const auto code = std::format(R"(
#include <cuda_runtime.h>
#include <deep_gemm/comm/dynamic_migration.cuh>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::comm::dynamic_migration_plan_kernel<{}, {}, {}>);
}}
)", ranks, experts, q);
    const auto kernel = jit->compile("sm90_dynamic_migration_plan", code);
    // This launch consumes all pre-dispatch CTAs' writes on the same stream.
    const auto opts = make_launch_options(1, std::min(512, (experts + 31) / 32 * 32), 0, 1, false);
    jit->launch(kernel, opts, hist.data_ptr(), ready.data_ptr(), local.data_ptr(), peers,
                epoch.data_ptr(), fast.data_ptr(), cuts.data_ptr(), recv.data_ptr(), meta.data_ptr(),
                sent.data_ptr(), scales ? scales->data_ptr() : nullptr, borrowed ? borrowed->data_ptr() : nullptr,
                static_cast<int>(rank), static_cast<int>(block_m));
}
} // namespace deep_gemm::sm90_migration
