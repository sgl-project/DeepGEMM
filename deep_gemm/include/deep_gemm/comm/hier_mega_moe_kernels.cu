// Native CUDA kernels for 2-level hierarchical cross-node MegaMoE.
//
// Provides 16-byte uint4 / 8-byte uint2 vectorized kernels:
//   - split_ids: split topk expert IDs into local-node (int32) and remote-node (int16)
//   - pack_fwd / unpack_fwd: 32B-aligned row-interleaved forward packet pack/unpack
//   - bf16_add: out = src_loc + src_rem (+ optional src_sh)
//   - quant_bf16_to_fp8_g32: BF16 -> FP8 E4M3 per-32 group quantization
//   - dequant_fp8_g32_add: FP8 E4M3 per-32 dequant + BF16 accumulate (+ optional src_sh)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <optional>
#include <stdexcept>
#include <string>

#define DG_HIER_CHECK_CUDA(expr)                                                            \
  do {                                                                                      \
    cudaError_t err__ = (expr);                                                             \
    if (err__ != cudaSuccess) {                                                             \
      throw std::runtime_error(                                                             \
          std::string("CUDA error at ") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + \
          cudaGetErrorString(err__));                                                       \
    }                                                                                       \
  } while (0)

namespace {

inline int pick_grid(int rows, int max_ctas) {
  if (rows <= 0) return 1;
  return std::max(1, std::min(rows, max_ctas));
}

__global__ void hier_split_ids_kernel(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ loc_out,
    int16_t* __restrict__ rem_out,
    int64_t n_elems,
    int32_t local_lo,
    int32_t local_hi,
    int32_t remote_lo,
    int32_t remote_hi) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_elems) return;
  const int32_t v = ids[idx];
  const bool is_loc = (v >= local_lo) && (v < local_hi);
  const bool is_rem = (v >= remote_lo) && (v < remote_hi);
  loc_out[idx] = is_loc ? (v - local_lo) : -1;
  rem_out[idx] = static_cast<int16_t>(is_rem ? (v - remote_lo) : -1);
}

__global__ void hier_pack_fwd_kernel(
    uint8_t* __restrict__ dst_base,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sf,
    const uint8_t* __restrict__ rem_ids_i16,
    const uint8_t* __restrict__ topk_w,
    int src_row_start,
    int dst_row_start,
    int count,
    int hidden,
    int sf_row_bytes,
    int ids_row_bytes,
    int w_row_bytes,
    int fwd_row_bytes) {
  const int b = blockIdx.x;
  const int nblk = gridDim.x;
  const int row_lo = (count * b) / nblk;
  const int row_hi = (count * (b + 1)) / nblk;
  if (row_lo >= row_hi) return;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int off_sf = hidden;
  const int off_ids = off_sf + sf_row_bytes;
  const int off_w = off_ids + ids_row_bytes;

  const int n_x_v4 = hidden >> 4;
  const int n_sf_v4 = sf_row_bytes >> 4;
  const int n_ids_v4 = ids_row_bytes >> 4;
  const int n_w_v4 = w_row_bytes >> 4;

  for (int r = row_lo; r < row_hi; ++r) {
    const int sr = src_row_start + r;
    uint8_t* dst_r = dst_base + static_cast<size_t>(dst_row_start + r) * fwd_row_bytes;

    const uint4* sx = reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(sr) * hidden);
    uint4* dx = reinterpret_cast<uint4*>(dst_r);
    for (int i = tid; i < n_x_v4; i += nthreads) {
      dx[i] = sx[i];
    }

    const uint4* ssf =
        reinterpret_cast<const uint4*>(x_sf + static_cast<size_t>(sr) * sf_row_bytes);
    uint4* dsf = reinterpret_cast<uint4*>(dst_r + off_sf);
    for (int i = tid; i < n_sf_v4; i += nthreads) {
      dsf[i] = ssf[i];
    }

    if ((ids_row_bytes & 15) == 0) {
      const uint4* sid =
          reinterpret_cast<const uint4*>(rem_ids_i16 + static_cast<size_t>(sr) * ids_row_bytes);
      uint4* did = reinterpret_cast<uint4*>(dst_r + off_ids);
      for (int i = tid; i < n_ids_v4; i += nthreads) {
        did[i] = sid[i];
      }
    } else {
      for (int i = tid; i < ids_row_bytes; i += nthreads) {
        dst_r[off_ids + i] = rem_ids_i16[static_cast<size_t>(sr) * ids_row_bytes + i];
      }
    }

    if ((w_row_bytes & 15) == 0) {
      const uint4* sw =
          reinterpret_cast<const uint4*>(topk_w + static_cast<size_t>(sr) * w_row_bytes);
      uint4* dw = reinterpret_cast<uint4*>(dst_r + off_w);
      for (int i = tid; i < n_w_v4; i += nthreads) {
        dw[i] = sw[i];
      }
    } else {
      for (int i = tid; i < w_row_bytes; i += nthreads) {
        dst_r[off_w + i] = topk_w[static_cast<size_t>(sr) * w_row_bytes + i];
      }
    }
  }
}

__global__ void hier_unpack_fwd_kernel(
    const uint8_t* __restrict__ src_base,
    uint8_t* __restrict__ dst_x,
    uint8_t* __restrict__ dst_sf,
    void* __restrict__ dst_ids_ptr,
    bool dst_ids_is_i64,
    uint8_t* __restrict__ dst_w,
    int src_row_start,
    int dst_row_start,
    int count,
    int hidden,
    int sf_row_bytes,
    int num_topk,
    int fwd_row_bytes) {
  const int b = blockIdx.x;
  const int nblk = gridDim.x;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  if (count <= 0) {
    if (dst_row_start == 0 && b == 0 && tid < num_topk) {
      if (dst_ids_is_i64) {
        reinterpret_cast<int64_t*>(dst_ids_ptr)[tid] = -1;
      } else {
        reinterpret_cast<int32_t*>(dst_ids_ptr)[tid] = -1;
      }
      reinterpret_cast<float*>(dst_w)[tid] = 0.0f;
    }
    return;
  }

  const int row_lo = (count * b) / nblk;
  const int row_hi = (count * (b + 1)) / nblk;
  if (row_lo >= row_hi) return;

  const int ids_row_bytes = num_topk * 2;
  const int w_row_bytes = num_topk * 4;
  const int off_sf = hidden;
  const int off_ids = off_sf + sf_row_bytes;
  const int off_w = off_ids + ids_row_bytes;

  const int n_x_v4 = hidden >> 4;
  const int n_sf_v4 = sf_row_bytes >> 4;
  const int n_w_v4 = w_row_bytes >> 4;

  for (int r = row_lo; r < row_hi; ++r) {
    const int dr = dst_row_start + r;
    const uint8_t* src_r = src_base + static_cast<size_t>(src_row_start + r) * fwd_row_bytes;

    const uint4* sx = reinterpret_cast<const uint4*>(src_r);
    uint4* dx = reinterpret_cast<uint4*>(dst_x + static_cast<size_t>(dr) * hidden);
    for (int i = tid; i < n_x_v4; i += nthreads) {
      dx[i] = sx[i];
    }

    const uint4* ssf = reinterpret_cast<const uint4*>(src_r + off_sf);
    uint4* dsf = reinterpret_cast<uint4*>(dst_sf + static_cast<size_t>(dr) * sf_row_bytes);
    for (int i = tid; i < n_sf_v4; i += nthreads) {
      dsf[i] = ssf[i];
    }

    const int16_t* sid16 = reinterpret_cast<const int16_t*>(src_r + off_ids);
    if (dst_ids_is_i64) {
      int64_t* did64 =
          reinterpret_cast<int64_t*>(dst_ids_ptr) + static_cast<size_t>(dr) * num_topk;
      for (int i = tid; i < num_topk; i += nthreads) {
        did64[i] = static_cast<int64_t>(sid16[i]);
      }
    } else {
      int32_t* did32 =
          reinterpret_cast<int32_t*>(dst_ids_ptr) + static_cast<size_t>(dr) * num_topk;
      for (int i = tid; i < num_topk; i += nthreads) {
        did32[i] = static_cast<int32_t>(sid16[i]);
      }
    }

    if ((w_row_bytes & 15) == 0) {
      const uint4* sw = reinterpret_cast<const uint4*>(src_r + off_w);
      uint4* dw = reinterpret_cast<uint4*>(dst_w + static_cast<size_t>(dr) * w_row_bytes);
      for (int i = tid; i < n_w_v4; i += nthreads) {
        dw[i] = sw[i];
      }
    } else {
      for (int i = tid; i < w_row_bytes; i += nthreads) {
        dst_w[static_cast<size_t>(dr) * w_row_bytes + i] = src_r[off_w + i];
      }
    }
  }
}

__global__ void hier_bf16_add_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ src_loc,
    const __nv_bfloat16* __restrict__ src_rem,
    const __nv_bfloat16* __restrict__ src_sh,
    int out_row_start,
    int loc_row_start,
    int rem_row_start,
    int sh_row_start,
    int count,
    int hidden) {
  const int b = blockIdx.x;
  const int nblk = gridDim.x;
  const int row_lo = (count * b) / nblk;
  const int row_hi = (count * (b + 1)) / nblk;
  if (row_lo >= row_hi) return;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int n_v4 = hidden >> 3;
  const bool has_sh = (src_sh != nullptr);

  for (int r = row_lo; r < row_hi; ++r) {
    uint4* dst_v =
        reinterpret_cast<uint4*>(out + static_cast<size_t>(out_row_start + r) * hidden);
    const uint4* loc_v =
        reinterpret_cast<const uint4*>(src_loc + static_cast<size_t>(loc_row_start + r) * hidden);
    const uint4* rem_v =
        reinterpret_cast<const uint4*>(src_rem + static_cast<size_t>(rem_row_start + r) * hidden);
    const uint4* sh_v = has_sh ? reinterpret_cast<const uint4*>(
                                     src_sh + static_cast<size_t>(sh_row_start + r) * hidden)
                               : nullptr;

    for (int i = tid; i < n_v4; i += nthreads) {
      uint4 lv = loc_v[i];
      uint4 rv = rem_v[i];
      uint4 sv = has_sh ? sh_v[i] : make_uint4(0, 0, 0, 0);

      const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
      const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
      const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
      uint4 dv;
      __nv_bfloat162* dp = reinterpret_cast<__nv_bfloat162*>(&dv);

#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fl = __bfloat1622float2(lp[j]);
        float2 fr = __bfloat1622float2(rp[j]);
        fl.x += fr.x;
        fl.y += fr.y;
        if (has_sh) {
          float2 fs = __bfloat1622float2(sp[j]);
          fl.x += fs.x;
          fl.y += fs.y;
        }
        dp[j] = __float22bfloat162_rn(fl);
      }
      dst_v[i] = dv;
    }
  }
}

__global__ void hier_quant_bf16_to_fp8_g32_kernel(
    uint8_t* __restrict__ out_base,
    const __nv_bfloat16* __restrict__ y_bf16,
    int src_row_start,
    int dst_row_start,
    int count,
    int hidden,
    int fp8_row_bytes) {
  const int b = blockIdx.x;
  const int nblk = gridDim.x;
  const int row_lo = (count * b) / nblk;
  const int row_hi = (count * (b + 1)) / nblk;
  if (row_lo >= row_hi) return;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int sub = tid & 3;
  const int g_tid = tid >> 2;
  const int g_stride = nthreads >> 2;
  const int n_groups = hidden >> 5;

  for (int r = row_lo; r < row_hi; ++r) {
    const uint4* in_v =
        reinterpret_cast<const uint4*>(y_bf16 + static_cast<size_t>(src_row_start + r) * hidden);
    uint8_t* out_r = out_base + static_cast<size_t>(dst_row_start + r) * fp8_row_bytes;
    uint2* q_v = reinterpret_cast<uint2*>(out_r);
    __nv_bfloat16* s_r = reinterpret_cast<__nv_bfloat16*>(out_r + hidden);

    for (int g = g_tid; g < n_groups; g += g_stride) {
      const int v_idx = (g << 2) + sub;
      uint4 raw = in_v[v_idx];
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);

      float vals[8];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(bp[j]);
        vals[2 * j] = f2.x;
        vals[2 * j + 1] = f2.y;
        amax = fmaxf(amax, fabsf(f2.x));
        amax = fmaxf(amax, fabsf(f2.y));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

      float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
      float inv_s = 1.0f / scale;

      uint2 packed;
      __nv_fp8_e4m3* qp = reinterpret_cast<__nv_fp8_e4m3*>(&packed);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float qf = fminf(fmaxf(vals[j] * inv_s, -448.0f), 448.0f);
        qp[j] = __nv_fp8_e4m3(qf);
      }
      q_v[v_idx] = packed;
      if (sub == 0) {
        s_r[g] = __float2bfloat16(scale);
      }
    }
  }
}

__global__ void hier_dequant_fp8_g32_add_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ src_loc,
    const uint8_t* __restrict__ recv_base,
    const __nv_bfloat16* __restrict__ src_sh,
    int out_row_start,
    int loc_row_start,
    int recv_row_start,
    int sh_row_start,
    int count,
    int hidden,
    int fp8_row_bytes) {
  const int b = blockIdx.x;
  const int nblk = gridDim.x;
  const int row_lo = (count * b) / nblk;
  const int row_hi = (count * (b + 1)) / nblk;
  if (row_lo >= row_hi) return;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int sub = tid & 3;
  const int g_tid = tid >> 2;
  const int g_stride = nthreads >> 2;
  const int n_groups = hidden >> 5;
  const bool has_sh = (src_sh != nullptr);

  for (int r = row_lo; r < row_hi; ++r) {
    uint4* dst_v =
        reinterpret_cast<uint4*>(out + static_cast<size_t>(out_row_start + r) * hidden);
    const uint4* loc_v =
        reinterpret_cast<const uint4*>(src_loc + static_cast<size_t>(loc_row_start + r) * hidden);
    const uint8_t* in_r = recv_base + static_cast<size_t>(recv_row_start + r) * fp8_row_bytes;
    const uint2* q_v = reinterpret_cast<const uint2*>(in_r);
    const __nv_bfloat16* s_r = reinterpret_cast<const __nv_bfloat16*>(in_r + hidden);
    const uint4* sh_v = has_sh ? reinterpret_cast<const uint4*>(
                                     src_sh + static_cast<size_t>(sh_row_start + r) * hidden)
                               : nullptr;

    for (int g = g_tid; g < n_groups; g += g_stride) {
      float scale = __bfloat162float(s_r[g]);
      const int v_idx = (g << 2) + sub;

      uint2 qraw = q_v[v_idx];
      const __nv_fp8_e4m3* qp = reinterpret_cast<const __nv_fp8_e4m3*>(&qraw);
      uint4 lv = loc_v[v_idx];
      const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
      uint4 sv = has_sh ? sh_v[v_idx] : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);

      uint4 dv;
      __nv_bfloat162* dp = reinterpret_cast<__nv_bfloat162*>(&dv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fl = __bfloat1622float2(lp[j]);
        fl.x += static_cast<float>(qp[2 * j]) * scale;
        fl.y += static_cast<float>(qp[2 * j + 1]) * scale;
        if (has_sh) {
          float2 fs = __bfloat1622float2(sp[j]);
          fl.x += fs.x;
          fl.y += fs.y;
        }
        dp[j] = __float22bfloat162_rn(fl);
      }
      dst_v[v_idx] = dv;
    }
  }
}

void split_ids(
    torch::Tensor ids,
    torch::Tensor loc_out,
    torch::Tensor rem_out,
    int64_t local_lo,
    int64_t local_hi,
    int64_t remote_lo,
    int64_t remote_hi) {
  const int64_t n = ids.numel();
  if (n <= 0) return;
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt32);
  TORCH_CHECK(
      loc_out.is_cuda() && loc_out.is_contiguous() && loc_out.scalar_type() == torch::kInt32 &&
      loc_out.numel() == n);
  TORCH_CHECK(
      rem_out.is_cuda() && rem_out.is_contiguous() && rem_out.scalar_type() == torch::kInt16 &&
      rem_out.numel() == n);
  c10::cuda::CUDAGuard guard(ids.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
  hier_split_ids_kernel<<<blocks, kThreads, 0, stream>>>(
      ids.data_ptr<int32_t>(),
      loc_out.data_ptr<int32_t>(),
      rem_out.data_ptr<int16_t>(),
      n,
      static_cast<int32_t>(local_lo),
      static_cast<int32_t>(local_hi),
      static_cast<int32_t>(remote_lo),
      static_cast<int32_t>(remote_hi));
  DG_HIER_CHECK_CUDA(cudaGetLastError());
}

void pack_fwd(
    torch::Tensor dst_u8,
    torch::Tensor x_fp8,
    torch::Tensor x_sf,
    torch::Tensor rem_ids_i16,
    torch::Tensor topk_w,
    int src_row_start,
    int dst_row_start,
    int count,
    int hidden,
    int sf_row_bytes,
    int num_topk,
    int fwd_row_bytes,
    int compute_ctas) {
  if (count <= 0) return;
  TORCH_CHECK(dst_u8.is_cuda() && dst_u8.is_contiguous() && dst_u8.scalar_type() == torch::kUInt8);
  TORCH_CHECK(x_fp8.is_cuda() && x_fp8.is_contiguous());
  TORCH_CHECK(x_sf.is_cuda() && x_sf.is_contiguous());
  TORCH_CHECK(rem_ids_i16.is_cuda() && rem_ids_i16.is_contiguous());
  TORCH_CHECK(topk_w.is_cuda() && topk_w.is_contiguous());
  TORCH_CHECK((hidden & 15) == 0 && (sf_row_bytes & 15) == 0 && (fwd_row_bytes & 15) == 0);
  c10::cuda::CUDAGuard guard(dst_u8.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = pick_grid(count, compute_ctas);
  hier_pack_fwd_kernel<<<grid, 256, 0, stream>>>(
      dst_u8.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(x_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(rem_ids_i16.data_ptr()),
      reinterpret_cast<const uint8_t*>(topk_w.data_ptr()),
      src_row_start,
      dst_row_start,
      count,
      hidden,
      sf_row_bytes,
      num_topk * 2,
      num_topk * 4,
      fwd_row_bytes);
  DG_HIER_CHECK_CUDA(cudaGetLastError());
}

void unpack_fwd(
    torch::Tensor src_u8,
    torch::Tensor dst_x,
    torch::Tensor dst_sf,
    torch::Tensor dst_ids,
    torch::Tensor dst_w,
    int src_row_start,
    int dst_row_start,
    int count,
    int hidden,
    int sf_row_bytes,
    int num_topk,
    int fwd_row_bytes,
    int compute_ctas) {
  TORCH_CHECK(src_u8.is_cuda() && src_u8.is_contiguous() && src_u8.scalar_type() == torch::kUInt8);
  TORCH_CHECK(dst_x.is_cuda() && dst_x.is_contiguous());
  TORCH_CHECK(dst_sf.is_cuda() && dst_sf.is_contiguous());
  TORCH_CHECK(
      dst_ids.is_cuda() && dst_ids.is_contiguous() &&
      (dst_ids.scalar_type() == torch::kInt32 || dst_ids.scalar_type() == torch::kInt64));
  TORCH_CHECK(dst_w.is_cuda() && dst_w.is_contiguous());
  TORCH_CHECK((hidden & 15) == 0 && (sf_row_bytes & 15) == 0 && (fwd_row_bytes & 15) == 0);
  if (count <= 0 && dst_row_start != 0) return;
  c10::cuda::CUDAGuard guard(dst_x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = (count <= 0) ? 1 : pick_grid(count, compute_ctas);
  hier_unpack_fwd_kernel<<<grid, 256, 0, stream>>>(
      src_u8.data_ptr<uint8_t>(),
      reinterpret_cast<uint8_t*>(dst_x.data_ptr()),
      reinterpret_cast<uint8_t*>(dst_sf.data_ptr()),
      dst_ids.data_ptr(),
      dst_ids.scalar_type() == torch::kInt64,
      reinterpret_cast<uint8_t*>(dst_w.data_ptr()),
      src_row_start,
      dst_row_start,
      count,
      hidden,
      sf_row_bytes,
      num_topk,
      fwd_row_bytes);
  DG_HIER_CHECK_CUDA(cudaGetLastError());
}

void bf16_add(
    torch::Tensor out,
    torch::Tensor src_loc,
    torch::Tensor src_rem,
    std::optional<torch::Tensor> src_sh,
    int out_row_start,
    int loc_row_start,
    int rem_row_start,
    int sh_row_start,
    int count,
    int hidden,
    int compute_ctas) {
  if (count <= 0) return;
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(
      src_loc.is_cuda() && src_loc.is_contiguous() && src_loc.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(
      src_rem.is_cuda() && src_rem.is_contiguous() && src_rem.scalar_type() == torch::kBFloat16);
  TORCH_CHECK((hidden & 7) == 0);
  const __nv_bfloat16* sh_ptr = nullptr;
  if (src_sh.has_value()) {
    TORCH_CHECK(
        src_sh->is_cuda() && src_sh->is_contiguous() && src_sh->scalar_type() == torch::kBFloat16);
    sh_ptr = reinterpret_cast<const __nv_bfloat16*>(src_sh->data_ptr());
  }
  c10::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = pick_grid(count, compute_ctas);
  hier_bf16_add_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(src_loc.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(src_rem.data_ptr()),
      sh_ptr,
      out_row_start,
      loc_row_start,
      rem_row_start,
      sh_row_start,
      count,
      hidden);
  DG_HIER_CHECK_CUDA(cudaGetLastError());
}

void quant_bf16_to_fp8_g32(
    torch::Tensor src_bf16,
    torch::Tensor out_u8,
    int src_row_start,
    int dst_row_start,
    int count,
    int hidden,
    int fp8_row_bytes,
    int compute_ctas) {
  if (count <= 0) return;
  TORCH_CHECK(
      src_bf16.is_cuda() && src_bf16.is_contiguous() && src_bf16.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(out_u8.is_cuda() && out_u8.is_contiguous() && out_u8.scalar_type() == torch::kUInt8);
  TORCH_CHECK((hidden & 31) == 0 && (fp8_row_bytes & 15) == 0);
  c10::cuda::CUDAGuard guard(src_bf16.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = pick_grid(count, compute_ctas);
  hier_quant_bf16_to_fp8_g32_kernel<<<grid, 256, 0, stream>>>(
      out_u8.data_ptr<uint8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(src_bf16.data_ptr()),
      src_row_start,
      dst_row_start,
      count,
      hidden,
      fp8_row_bytes);
  DG_HIER_CHECK_CUDA(cudaGetLastError());
}

void dequant_fp8_g32_add(
    torch::Tensor out,
    torch::Tensor src_loc,
    torch::Tensor in_u8,
    std::optional<torch::Tensor> src_sh,
    int out_row_start,
    int loc_row_start,
    int recv_row_start,
    int sh_row_start,
    int count,
    int hidden,
    int fp8_row_bytes,
    int compute_ctas) {
  if (count <= 0) return;
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(
      src_loc.is_cuda() && src_loc.is_contiguous() && src_loc.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(in_u8.is_cuda() && in_u8.is_contiguous() && in_u8.scalar_type() == torch::kUInt8);
  TORCH_CHECK((hidden & 31) == 0 && (fp8_row_bytes & 15) == 0);
  const __nv_bfloat16* sh_ptr = nullptr;
  if (src_sh.has_value()) {
    TORCH_CHECK(
        src_sh->is_cuda() && src_sh->is_contiguous() && src_sh->scalar_type() == torch::kBFloat16);
    sh_ptr = reinterpret_cast<const __nv_bfloat16*>(src_sh->data_ptr());
  }
  c10::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = pick_grid(count, compute_ctas);
  hier_dequant_fp8_g32_add_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(src_loc.data_ptr()),
      in_u8.data_ptr<uint8_t>(),
      sh_ptr,
      out_row_start,
      loc_row_start,
      recv_row_start,
      sh_row_start,
      count,
      hidden,
      fp8_row_bytes);
  DG_HIER_CHECK_CUDA(cudaGetLastError());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("split_ids", &split_ids);
  m.def("pack_fwd", &pack_fwd);
  m.def("unpack_fwd", &unpack_fwd);
  m.def("bf16_add", &bf16_add);
  m.def("quant_bf16_to_fp8_g32", &quant_bf16_to_fp8_g32);
  m.def("dequant_fp8_g32_add", &dequant_fp8_g32_add);
}
