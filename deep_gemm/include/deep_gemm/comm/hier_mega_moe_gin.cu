// Standalone GPU-Initiated RDMA (NCCL 2.30+ Device API GIN / GDAKI IBGDA)
// twin-exchange extension for 2-level hierarchical cross-node MegaMoE.
//
// Keeps _C.fp8_fp4_mega_moe completely unmodified.
// - comm_stream ONLY runs minimal num_ctas (e.g. 4 CTAs x 32 threads) fused
//   full-duplex gin_put_wait_kernel (put + waitSignalMeetShadow + flush in 1 launch).
// - cur_stream runs high-CTA (32-64 CTAs) 16-byte uint4 vectorized pack / unpack /
//   bf16_add / fp8_g32_quant / fp8_g32_dequant_add kernels.
// - Rolling 64-bit shadow signals + optional device-side count exchange make every
//   operation 100% CUDA-graph capturable, including shared_experts || GIN overlap!

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                                     \
  do {                                                                                       \
    cudaError_t err__ = (expr);                                                              \
    if (err__ != cudaSuccess) {                                                              \
      throw std::runtime_error(                                                              \
          std::string("CUDA error at ") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + \
          cudaGetErrorString(err__));                                                        \
    }                                                                                        \
  } while (0)

#define CHECK_NCCL(expr)                                                                     \
  do {                                                                                       \
    ncclResult_t res__ = (expr);                                                             \
    if (res__ != ncclSuccess) {                                                              \
      throw std::runtime_error(                                                              \
          std::string("NCCL error at ") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + \
          ncclGetErrorString(res__));                                                        \
    }                                                                                        \
  } while (0)

static inline size_t align_up(size_t n, size_t a) {
  return (n + a - 1) & ~(a - 1);
}

static inline int pick_grid(int rows, int max_ctas) {
  if (rows <= 0) return 1;
  return std::max(1, std::min(rows, max_ctas));
}

// ---------------------------------------------------------------------------
// 16B vectorized pack / unpack / bf16 add / fp8 g32 quant & dequant helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void pack_fwd_rows(
    uint8_t* __restrict__ dst_base,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sf,
    const uint8_t* __restrict__ rem_ids_i16,
    const uint8_t* __restrict__ topk_w,
    int src_row_start,
    int dst_row_start,
    int row_lo,
    int row_hi,
    int hidden,
    int sf_row_bytes,
    int ids_row_bytes,
    int w_row_bytes,
    int fwd_row_bytes) {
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

    const uint4* ssf = reinterpret_cast<const uint4*>(x_sf + static_cast<size_t>(sr) * sf_row_bytes);
    uint4* dsf = reinterpret_cast<uint4*>(dst_r + off_sf);
    for (int i = tid; i < n_sf_v4; i += nthreads) {
      dsf[i] = ssf[i];
    }

    if ((ids_row_bytes & 15) == 0) {
      const uint4* sid = reinterpret_cast<const uint4*>(rem_ids_i16 + static_cast<size_t>(sr) * ids_row_bytes);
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
      const uint4* sw = reinterpret_cast<const uint4*>(topk_w + static_cast<size_t>(sr) * w_row_bytes);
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

__device__ __forceinline__ void unpack_fwd_rows(
    const uint8_t* __restrict__ src_base,
    uint8_t* __restrict__ dst_x,
    uint8_t* __restrict__ dst_sf,
    void* __restrict__ dst_ids_ptr,
    bool dst_ids_is_i64,
    uint8_t* __restrict__ dst_w,
    int src_row_start,
    int dst_row_start,
    int row_lo,
    int row_hi,
    int hidden,
    int sf_row_bytes,
    int num_topk,
    int fwd_row_bytes) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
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
      int64_t* did64 = reinterpret_cast<int64_t*>(dst_ids_ptr) + static_cast<size_t>(dr) * num_topk;
      for (int i = tid; i < num_topk; i += nthreads) {
        did64[i] = static_cast<int64_t>(sid16[i]);
      }
    } else {
      int32_t* did32 = reinterpret_cast<int32_t*>(dst_ids_ptr) + static_cast<size_t>(dr) * num_topk;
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

__device__ __forceinline__ void bf16_add_rows_v4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ src_loc,
    const __nv_bfloat16* __restrict__ src_rem,
    const __nv_bfloat16* __restrict__ src_sh,
    int out_row_start,
    int loc_row_start,
    int rem_row_start,
    int sh_row_start,
    int row_lo,
    int row_hi,
    int hidden) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int n_v4 = hidden >> 3;
  const bool has_sh = (src_sh != nullptr);

  for (int r = row_lo; r < row_hi; ++r) {
    uint4* dst_v = reinterpret_cast<uint4*>(out + static_cast<size_t>(out_row_start + r) * hidden);
    const uint4* loc_v = reinterpret_cast<const uint4*>(src_loc + static_cast<size_t>(loc_row_start + r) * hidden);
    const uint4* rem_v = reinterpret_cast<const uint4*>(src_rem + static_cast<size_t>(rem_row_start + r) * hidden);
    const uint4* sh_v =
        has_sh ? reinterpret_cast<const uint4*>(src_sh + static_cast<size_t>(sh_row_start + r) * hidden) : nullptr;

    for (int i = tid; i < n_v4; i += nthreads) {
      uint4 lv = loc_v[i];
      uint4 rv = rem_v[i];
      uint4 sv = has_sh ? sh_v[i] : make_uint4(0, 0, 0, 0);

      __nv_bfloat162* lp = reinterpret_cast<__nv_bfloat162*>(&lv);
      __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);
      __nv_bfloat162* sp = reinterpret_cast<__nv_bfloat162*>(&sv);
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

__device__ __forceinline__ void fp8_quant_rows_v4(
    uint8_t* __restrict__ out_base,
    const __nv_bfloat16* __restrict__ y_bf16,
    int src_row_start,
    int dst_row_start,
    int row_lo,
    int row_hi,
    int hidden,
    int fp8_row_bytes) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int sub = tid & 3;
  const int g_tid = tid >> 2;
  const int g_stride = nthreads >> 2;
  const int n_groups = hidden >> 5;

  for (int r = row_lo; r < row_hi; ++r) {
    const uint4* in_v = reinterpret_cast<const uint4*>(y_bf16 + static_cast<size_t>(src_row_start + r) * hidden);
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

__device__ __forceinline__ void fp8_dequant_add_rows_v4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ src_loc,
    const uint8_t* __restrict__ recv_base,
    const __nv_bfloat16* __restrict__ src_sh,
    int out_row_start,
    int loc_row_start,
    int recv_row_start,
    int sh_row_start,
    int row_lo,
    int row_hi,
    int hidden,
    int fp8_row_bytes) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int sub = tid & 3;
  const int g_tid = tid >> 2;
  const int g_stride = nthreads >> 2;
  const int n_groups = hidden >> 5;
  const bool has_sh = (src_sh != nullptr);

  for (int r = row_lo; r < row_hi; ++r) {
    uint4* dst_v = reinterpret_cast<uint4*>(out + static_cast<size_t>(out_row_start + r) * hidden);
    const uint4* loc_v = reinterpret_cast<const uint4*>(src_loc + static_cast<size_t>(loc_row_start + r) * hidden);
    const uint8_t* in_r = recv_base + static_cast<size_t>(recv_row_start + r) * fp8_row_bytes;
    const uint2* q_v = reinterpret_cast<const uint2*>(in_r);
    const __nv_bfloat16* s_r = reinterpret_cast<const __nv_bfloat16*>(in_r + hidden);
    const uint4* sh_v =
        has_sh ? reinterpret_cast<const uint4*>(src_sh + static_cast<size_t>(sh_row_start + r) * hidden) : nullptr;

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

// ---------------------------------------------------------------------------
// High-CTA vectorized compute kernels (run on cur_stream)
// ---------------------------------------------------------------------------
__global__ void split_and_pack_fwd_kernel(
    uint8_t* __restrict__ dst_base,
    void* dst_loc_ids_ptr,
    bool dst_loc_ids_is_i64,
    const void* src_ids_ptr,
    bool src_ids_is_i64,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sf,
    const uint8_t* __restrict__ topk_w,
    int local_lo,
    int local_hi,
    int remote_lo,
    int remote_hi,
    int src_row_start,
    int dst_row_start,
    int count,
    int hidden,
    int sf_row_bytes,
    int num_topk,
    int fwd_row_bytes) {
  const int b = blockIdx.x;
  const int nblk = gridDim.x;
  const int row_lo = (count * b) / nblk;
  const int row_hi = (count * (b + 1)) / nblk;
  if (row_lo >= row_hi) return;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int ids_row_bytes = num_topk * 2;
  const int w_row_bytes = num_topk * 4;
  const int off_sf = hidden;
  const int off_ids = off_sf + sf_row_bytes;
  const int off_w = off_ids + ids_row_bytes;

  const int n_x_v4 = hidden >> 4;
  const int n_sf_v4 = sf_row_bytes >> 4;
  const int n_w_v4 = w_row_bytes >> 4;

  for (int r = row_lo; r < row_hi; ++r) {
    const int sr = src_row_start + r;
    uint8_t* dst_r = dst_base + static_cast<size_t>(dst_row_start + r) * fwd_row_bytes;

    const uint4* sx = reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(sr) * hidden);
    uint4* dx = reinterpret_cast<uint4*>(dst_r);
    for (int i = tid; i < n_x_v4; i += nthreads) {
      dx[i] = sx[i];
    }

    const uint4* ssf = reinterpret_cast<const uint4*>(x_sf + static_cast<size_t>(sr) * sf_row_bytes);
    uint4* dsf = reinterpret_cast<uint4*>(dst_r + off_sf);
    for (int i = tid; i < n_sf_v4; i += nthreads) {
      dsf[i] = ssf[i];
    }

    int16_t* dst_rem16 = reinterpret_cast<int16_t*>(dst_r + off_ids);
    for (int k = tid; k < num_topk; k += nthreads) {
      const int64_t idx = static_cast<int64_t>(sr) * num_topk + k;
      const int v = src_ids_is_i64 ? static_cast<int>(reinterpret_cast<const int64_t*>(src_ids_ptr)[idx])
                                   : reinterpret_cast<const int32_t*>(src_ids_ptr)[idx];
      const int loc_v = (v >= local_lo && v < local_hi) ? (v - local_lo) : -1;
      const int16_t rem_v = (v >= remote_lo && v < remote_hi) ? static_cast<int16_t>(v - remote_lo) : int16_t{-1};
      if (dst_loc_ids_is_i64) {
        reinterpret_cast<int64_t*>(dst_loc_ids_ptr)[idx] = static_cast<int64_t>(loc_v);
      } else {
        reinterpret_cast<int32_t*>(dst_loc_ids_ptr)[idx] = loc_v;
      }
      dst_rem16[k] = rem_v;
    }

    if ((w_row_bytes & 15) == 0) {
      const uint4* sw = reinterpret_cast<const uint4*>(topk_w + static_cast<size_t>(sr) * w_row_bytes);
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

__global__ void pack_fwd_only_kernel(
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
  pack_fwd_rows(
      dst_base,
      x_fp8,
      x_sf,
      rem_ids_i16,
      topk_w,
      src_row_start,
      dst_row_start,
      row_lo,
      row_hi,
      hidden,
      sf_row_bytes,
      ids_row_bytes,
      w_row_bytes,
      fwd_row_bytes);
}

__global__ void unpack_fwd_only_kernel(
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
  if (count <= 0) {
    if (dst_row_start == 0 && b == 0 && threadIdx.x < num_topk) {
      if (dst_ids_is_i64) {
        reinterpret_cast<int64_t*>(dst_ids_ptr)[threadIdx.x] = -1;
      } else {
        reinterpret_cast<int32_t*>(dst_ids_ptr)[threadIdx.x] = -1;
      }
      reinterpret_cast<float*>(dst_w)[threadIdx.x] = 0.0f;
    }
    return;
  }
  const int row_lo = (count * b) / nblk;
  const int row_hi = (count * (b + 1)) / nblk;
  if (row_lo >= row_hi) return;
  unpack_fwd_rows(
      src_base,
      dst_x,
      dst_sf,
      dst_ids_ptr,
      dst_ids_is_i64,
      dst_w,
      src_row_start,
      dst_row_start,
      row_lo,
      row_hi,
      hidden,
      sf_row_bytes,
      num_topk,
      fwd_row_bytes);
}

__global__ void bf16_add_only_kernel(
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
  bf16_add_rows_v4(
      out, src_loc, src_rem, src_sh, out_row_start, loc_row_start, rem_row_start, sh_row_start, row_lo, row_hi, hidden);
}

__global__ void fp8_quant_only_kernel(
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
  fp8_quant_rows_v4(out_base, y_bf16, src_row_start, dst_row_start, row_lo, row_hi, hidden, fp8_row_bytes);
}

__global__ void fp8_dequant_add_only_kernel(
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
  fp8_dequant_add_rows_v4(
      out,
      src_loc,
      recv_base,
      src_sh,
      out_row_start,
      loc_row_start,
      recv_row_start,
      sh_row_start,
      row_lo,
      row_hi,
      hidden,
      fp8_row_bytes);
}

// ---------------------------------------------------------------------------
// Single-launch full-duplex GIN put + wait + flush kernel (num_ctas x 32 threads).
// Handles arbitrary asymmetric send_rows (including 0) cleanly with zero deadlock.
// ---------------------------------------------------------------------------
__global__ void gin_put_wait_kernel(
    ncclDevComm dev_comm,
    int peer,
    ncclWindow_t dst_win,
    ncclWindow_t src_win,
    size_t dst_base_off,
    size_t src_base_off,
    int send_rows,
    int row_bytes,
    int sig_base) {
  const int b = blockIdx.x;
  const int num_ctas = gridDim.x;
  const int row_lo = (send_rows * b) / num_ctas;
  const int row_hi = (send_rows * (b + 1)) / num_ctas;

  ncclGin gin(dev_comm, b);
  const ncclGinSignal_t sig = static_cast<ncclGinSignal_t>(sig_base + b);
  const size_t nbytes = static_cast<size_t>(row_hi - row_lo) * row_bytes;
  if (nbytes > 0) {
    const size_t delta = static_cast<size_t>(row_lo) * row_bytes;
    gin.put(
        ncclTeamRail(dev_comm),
        peer,
        dst_win,
        dst_base_off + delta,
        src_win,
        src_base_off + delta,
        nbytes,
        ncclGin_StrongSignalInc{sig},
        ncclGin_None{},
        ncclCoopCta{});
  } else {
    gin.signal(ncclTeamRail(dev_comm), peer, ncclGin_StrongSignalInc{sig}, ncclCoopCta{});
  }
  if (threadIdx.x == 0) {
    gin.increaseSignalShadow(sig, 1);
  }
  __syncthreads();
  gin.waitSignalMeetShadow(ncclCoopCta{}, sig);
  gin.flush(ncclCoopCta{});
}

__global__ void gin_fwd_put_wait_unpack_kernel(
    ncclDevComm dev_comm,
    int peer,
    ncclWindow_t dst_win,
    ncclWindow_t src_win,
    const uint8_t* __restrict__ fwd_recv_base,
    uint8_t* __restrict__ dst_x,
    uint8_t* __restrict__ dst_sf,
    void* __restrict__ dst_ids_ptr,
    bool dst_ids_is_i64,
    uint8_t* __restrict__ dst_w,
    int send_row_start,
    int recv_row_start,
    int dst_row_start,
    int send_rows,
    int recv_rows,
    int hidden,
    int sf_row_bytes,
    int num_topk,
    int fwd_row_bytes,
    int sig_base) {
  const int b = blockIdx.x;
  const int num_ctas = gridDim.x;
  const int s_lo = (send_rows * b) / num_ctas;
  const int s_hi = (send_rows * (b + 1)) / num_ctas;

  ncclGin gin(dev_comm, b);
  const ncclGinSignal_t sig = static_cast<ncclGinSignal_t>(sig_base + b);
  const size_t nbytes = static_cast<size_t>(s_hi - s_lo) * fwd_row_bytes;
  if (nbytes > 0) {
    const size_t dst_off = static_cast<size_t>(recv_row_start + s_lo) * fwd_row_bytes;
    const size_t src_off = static_cast<size_t>(send_row_start + s_lo) * fwd_row_bytes;
    gin.put(
        ncclTeamRail(dev_comm),
        peer,
        dst_win,
        dst_off,
        src_win,
        src_off,
        nbytes,
        ncclGin_StrongSignalInc{sig},
        ncclGin_None{},
        ncclCoopCta{});
  } else {
    gin.signal(ncclTeamRail(dev_comm), peer, ncclGin_StrongSignalInc{sig}, ncclCoopCta{});
  }
  if (threadIdx.x == 0) {
    gin.increaseSignalShadow(sig, 1);
  }
  __syncthreads();
  gin.waitSignalMeetShadow(ncclCoopCta{}, sig);
  gin.flush(ncclCoopCta{});
  __syncthreads();

  // Peer CTA b sent rows [r_lo, r_hi) on signal (sig_base + b), so those rows
  // are guaranteed visible in fwd_recv_base without any cross-CTA barrier.
  if (recv_rows > 0) {
    const int r_lo = (recv_rows * b) / num_ctas;
    const int r_hi = (recv_rows * (b + 1)) / num_ctas;
    if (r_lo < r_hi) {
      unpack_fwd_rows(
          fwd_recv_base,
          dst_x,
          dst_sf,
          dst_ids_ptr,
          dst_ids_is_i64,
          dst_w,
          recv_row_start,
          dst_row_start,
          r_lo,
          r_hi,
          hidden,
          sf_row_bytes,
          num_topk,
          fwd_row_bytes);
    }
  } else if (dst_row_start == 0 && b == 0 && threadIdx.x < num_topk) {
    if (dst_ids_is_i64) {
      reinterpret_cast<int64_t*>(dst_ids_ptr)[threadIdx.x] = -1;
    } else {
      reinterpret_cast<int32_t*>(dst_ids_ptr)[threadIdx.x] = -1;
    }
    reinterpret_cast<float*>(dst_w)[threadIdx.x] = 0.0f;
  }
}

__global__ void gin_split_pack_fwd_put_wait_unpack_kernel(
    ncclDevComm dev_comm,
    int peer,
    ncclWindow_t dst_win,
    ncclWindow_t src_win,
    uint8_t* __restrict__ fwd_send_base,
    const uint8_t* __restrict__ fwd_recv_base,
    uint8_t* buf_x,
    uint8_t* buf_sf,
    void* buf_ids_ptr,
    bool buf_ids_is_i64,
    uint8_t* buf_w,
    const void* src_ids_ptr,
    bool src_ids_is_i64,
    int local_lo,
    int local_hi,
    int remote_lo,
    int remote_hi,
    int send_row_start,
    int recv_row_start,
    int dst_row_start,
    int send_rows,
    int recv_rows,
    int hidden,
    int sf_row_bytes,
    int num_topk,
    int fwd_row_bytes,
    int sig_base) {
  const int b = blockIdx.x;
  const int num_ctas = gridDim.x;
  const int s_lo = (send_rows * b) / num_ctas;
  const int s_hi = (send_rows * (b + 1)) / num_ctas;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int ids_row_bytes = num_topk * 2;
  const int w_row_bytes = num_topk * 4;
  const int off_sf = hidden;
  const int off_ids = off_sf + sf_row_bytes;
  const int off_w = off_ids + ids_row_bytes;
  const int n_x_v4 = hidden >> 4;
  const int n_sf_v4 = sf_row_bytes >> 4;
  const int n_w_v4 = w_row_bytes >> 4;

  // Phase 1: Split local/remote expert IDs and pack CTA b's send slice [s_lo, s_hi)
  // directly into fwd_send_base before issuing CTA b's RDMA put.
  if (s_lo < s_hi) {
    for (int r = s_lo; r < s_hi; ++r) {
      uint8_t* dst_r = fwd_send_base + static_cast<size_t>(send_row_start + r) * fwd_row_bytes;

      const uint4* sx = reinterpret_cast<const uint4*>(buf_x + static_cast<size_t>(r) * hidden);
      uint4* dx = reinterpret_cast<uint4*>(dst_r);
      for (int i = tid; i < n_x_v4; i += nthreads) {
        dx[i] = sx[i];
      }

      const uint4* ssf = reinterpret_cast<const uint4*>(buf_sf + static_cast<size_t>(r) * sf_row_bytes);
      uint4* dsf = reinterpret_cast<uint4*>(dst_r + off_sf);
      for (int i = tid; i < n_sf_v4; i += nthreads) {
        dsf[i] = ssf[i];
      }

      int16_t* dst_rem16 = reinterpret_cast<int16_t*>(dst_r + off_ids);
      for (int k = tid; k < num_topk; k += nthreads) {
        const int64_t idx = static_cast<int64_t>(r) * num_topk + k;
        const int v = src_ids_is_i64 ? static_cast<int>(reinterpret_cast<const int64_t*>(src_ids_ptr)[idx])
                                     : reinterpret_cast<const int32_t*>(src_ids_ptr)[idx];
        const int loc_v = (v >= local_lo && v < local_hi) ? (v - local_lo) : -1;
        const int16_t rem_v = (v >= remote_lo && v < remote_hi) ? static_cast<int16_t>(v - remote_lo) : int16_t{-1};
        if (buf_ids_is_i64) {
          reinterpret_cast<int64_t*>(buf_ids_ptr)[idx] = static_cast<int64_t>(loc_v);
        } else {
          reinterpret_cast<int32_t*>(buf_ids_ptr)[idx] = loc_v;
        }
        dst_rem16[k] = rem_v;
      }

      if ((w_row_bytes & 15) == 0) {
        const uint4* sw = reinterpret_cast<const uint4*>(buf_w + static_cast<size_t>(r) * w_row_bytes);
        uint4* dw = reinterpret_cast<uint4*>(dst_r + off_w);
        for (int i = tid; i < n_w_v4; i += nthreads) {
          dw[i] = sw[i];
        }
      } else {
        for (int i = tid; i < w_row_bytes; i += nthreads) {
          dst_r[off_w + i] = buf_w[static_cast<size_t>(r) * w_row_bytes + i];
        }
      }
    }
    // Ensure NIC DMA observes all packed writes in fwd_send_base before gin.put.
    __threadfence_system();
    __syncthreads();
  }

  ncclGin gin(dev_comm, b);
  const ncclGinSignal_t sig = static_cast<ncclGinSignal_t>(sig_base + b);
  const size_t nbytes = static_cast<size_t>(s_hi - s_lo) * fwd_row_bytes;
  if (nbytes > 0) {
    const size_t dst_off = static_cast<size_t>(recv_row_start + s_lo) * fwd_row_bytes;
    const size_t src_off = static_cast<size_t>(send_row_start + s_lo) * fwd_row_bytes;
    gin.put(
        ncclTeamRail(dev_comm),
        peer,
        dst_win,
        dst_off,
        src_win,
        src_off,
        nbytes,
        ncclGin_StrongSignalInc{sig},
        ncclGin_None{},
        ncclCoopCta{});
  } else {
    gin.signal(ncclTeamRail(dev_comm), peer, ncclGin_StrongSignalInc{sig}, ncclCoopCta{});
  }
  if (tid == 0) {
    gin.increaseSignalShadow(sig, 1);
  }
  __syncthreads();
  gin.waitSignalMeetShadow(ncclCoopCta{}, sig);
  gin.flush(ncclCoopCta{});
  __syncthreads();

  // Phase 2: Unpack CTA b's received slice [r_lo, r_hi) directly into buf[dst_row_start:].
  if (recv_rows > 0) {
    const int r_lo = (recv_rows * b) / num_ctas;
    const int r_hi = (recv_rows * (b + 1)) / num_ctas;
    if (r_lo < r_hi) {
      unpack_fwd_rows(
          fwd_recv_base,
          buf_x,
          buf_sf,
          buf_ids_ptr,
          buf_ids_is_i64,
          buf_w,
          recv_row_start,
          dst_row_start,
          r_lo,
          r_hi,
          hidden,
          sf_row_bytes,
          num_topk,
          fwd_row_bytes);
    }
  } else if (dst_row_start == 0 && b == 0 && tid < num_topk) {
    if (buf_ids_is_i64) {
      reinterpret_cast<int64_t*>(buf_ids_ptr)[tid] = -1;
    } else {
      reinterpret_cast<int32_t*>(buf_ids_ptr)[tid] = -1;
    }
    reinterpret_cast<float*>(buf_w)[tid] = 0.0f;
  }
}

__global__ void gin_bwd_bf16_put_wait_add_kernel(
    ncclDevComm dev_comm,
    int peer,
    ncclWindow_t dst_win,
    ncclWindow_t src_win,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ src_loc,
    const __nv_bfloat16* __restrict__ src_rem_base,
    const __nv_bfloat16* __restrict__ src_sh,
    int send_row_start,
    int recv_row_start,
    int send_rows,
    int recv_rows,
    int hidden,
    int sig_base) {
  const int b = blockIdx.x;
  const int num_ctas = gridDim.x;
  const int row_bytes = hidden * 2;
  const int s_lo = (send_rows * b) / num_ctas;
  const int s_hi = (send_rows * (b + 1)) / num_ctas;

  ncclGin gin(dev_comm, b);
  const ncclGinSignal_t sig = static_cast<ncclGinSignal_t>(sig_base + b);
  const size_t nbytes = static_cast<size_t>(s_hi - s_lo) * row_bytes;
  if (nbytes > 0) {
    const size_t dst_off = static_cast<size_t>(recv_row_start + s_lo) * row_bytes;
    const size_t src_off = static_cast<size_t>(send_row_start + s_lo) * row_bytes;
    gin.put(
        ncclTeamRail(dev_comm),
        peer,
        dst_win,
        dst_off,
        src_win,
        src_off,
        nbytes,
        ncclGin_StrongSignalInc{sig},
        ncclGin_None{},
        ncclCoopCta{});
  } else {
    gin.signal(ncclTeamRail(dev_comm), peer, ncclGin_StrongSignalInc{sig}, ncclCoopCta{});
  }
  if (threadIdx.x == 0) {
    gin.increaseSignalShadow(sig, 1);
  }
  __syncthreads();
  gin.waitSignalMeetShadow(ncclCoopCta{}, sig);
  gin.flush(ncclCoopCta{});
  __syncthreads();

  if (recv_rows > 0) {
    const int r_lo = (recv_rows * b) / num_ctas;
    const int r_hi = (recv_rows * (b + 1)) / num_ctas;
    if (r_lo < r_hi) {
      bf16_add_rows_v4(out, src_loc, src_rem_base, src_sh, 0, 0, recv_row_start, 0, r_lo, r_hi, hidden);
    }
  }
}

// Device-side t_loc / t_twin exchange via ncclGin::putValue
__global__ void gin_exchange_count_kernel(
    ncclDevComm dev_comm,
    int peer,
    ncclWindow_t meta_win,
    const int64_t* __restrict__ d_t_loc,
    int64_t* __restrict__ d_meta_recv,
    int sig_id) {
  ncclGin gin(dev_comm, 0);
  const ncclGinSignal_t sig = static_cast<ncclGinSignal_t>(sig_id);
  uint64_t val = static_cast<uint64_t>(*d_t_loc);
  gin.putValue(ncclTeamRail(dev_comm), peer, meta_win, 0, val, ncclGin_StrongSignalInc{sig}, ncclCoopThread{});
  gin.increaseSignalShadow(sig, 1);
  gin.waitSignalMeetShadow(ncclCoopThread{}, sig);
  gin.flush(ncclCoopThread{});
}

// ---------------------------------------------------------------------------
// Host wrapper exposed to Python via pybind11
// ---------------------------------------------------------------------------
class GinTwinExchange {
 public:
  GinTwinExchange(
      const std::string& uid_bytes,
      int my_rank,
      int n_ranks,
      int max_tokens,
      int hidden,
      int sf_row_bytes,
      int num_topk,
      int num_ctas,
      bool alloc_fp8_bwd = true)
      : my_rank_(my_rank),
        peer_(1 - my_rank),
        max_tokens_(max_tokens),
        hidden_(hidden),
        sf_row_bytes_(sf_row_bytes),
        num_topk_(num_topk),
        num_ctas_(num_ctas),
        alloc_fp8_bwd_(alloc_fp8_bwd) {
    if (uid_bytes.size() != sizeof(ncclUniqueId)) {
      throw std::runtime_error("Invalid ncclUniqueId size");
    }
    if (n_ranks != 2 || (my_rank != 0 && my_rank != 1)) {
      throw std::runtime_error("GinTwinExchange requires n_ranks == 2 and my_rank in {0, 1}");
    }
    ncclUniqueId uid;
    std::memcpy(&uid, uid_bytes.data(), sizeof(ncclUniqueId));

    CHECK_CUDA(cudaGetDevice(&device_));
    CHECK_NCCL(ncclCommInitRank(&comm_, n_ranks, uid, my_rank));

    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    CHECK_NCCL(ncclCommQueryProperties(comm_, &props));
    device_api_support_ = props.deviceApiSupport;
    queried_gin_type_ = static_cast<int>(props.ginType);
    railed_gin_type_ = static_cast<int>(props.railedGinType);
    gin_conn_type_ = static_cast<int>(props.ginConnectionType);
    gdaki_supported_ = props.ginSupport[NCCL_GIN_TYPE_GDAKI];
    proxy_supported_ = props.ginSupport[NCCL_GIN_TYPE_PROXY];

    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.ginForceEnable = false;
    reqs.ginConnectionType =
        (props.ginConnectionType != NCCL_GIN_CONNECTION_NONE) ? props.ginConnectionType : NCCL_GIN_CONNECTION_RAIL;
    reqs.ginContextCount = num_ctas_;
    reqs.ginSignalCount = 64;
    reqs.ginCounterCount = 0;
    reqs.ginStrongSignalsRequired = true;
    reqs.ginVaSignalsRequired = false;
    reqs.ginType = gdaki_supported_ ? NCCL_GIN_TYPE_GDAKI : NCCL_GIN_TYPE_NONE;
    ncclResult_t dev_res = ncclDevCommCreate(comm_, &reqs, &dev_comm_);
    if (dev_res != ncclSuccess) {
      throw std::runtime_error(
          std::string("ncclDevCommCreate failed: ") + ncclGetErrorString(dev_res) + " (" + info() + ")");
    }
    has_dev_comm_ = true;

    fwd_row_bytes_ =
        static_cast<int>(align_up(static_cast<size_t>(hidden) + sf_row_bytes + num_topk * 2 + num_topk * 4, 32));
    fp8_row_bytes_ = static_cast<int>(align_up(static_cast<size_t>(hidden) + (hidden / 32) * 2, 32));

    const size_t fwd_bytes = align_up(static_cast<size_t>(max_tokens) * fwd_row_bytes_, 4096);
    const size_t y_bytes = align_up(static_cast<size_t>(max_tokens) * hidden * 2, 4096);
    const size_t bwd_fp8_bytes = align_up(static_cast<size_t>(max_tokens) * fp8_row_bytes_, 4096);
    const size_t meta_bytes = 4096;

    alloc_and_register(&fwd_send_ptr_, &fwd_send_win_, fwd_bytes);
    alloc_and_register(&fwd_recv_ptr_, &fwd_recv_win_, fwd_bytes);
    alloc_and_register(&y_for_twin_ptr_, &y_for_twin_win_, y_bytes);
    alloc_and_register(&y_from_twin_ptr_, &y_from_twin_win_, y_bytes);
    if (alloc_fp8_bwd_) {
      alloc_and_register(&bwd_fp8_send_ptr_, &bwd_fp8_send_win_, bwd_fp8_bytes);
      alloc_and_register(&bwd_fp8_recv_ptr_, &bwd_fp8_recv_win_, bwd_fp8_bytes);
    }
    alloc_and_register(&meta_recv_ptr_, &meta_recv_win_, meta_bytes);

    total_win_bytes_ = fwd_bytes * 2 + y_bytes * 2 + (alloc_fp8_bwd_ ? bwd_fp8_bytes * 2 : 0) + meta_bytes;

    auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, device_);
    y_for_twin_tensor_ = torch::from_blob(y_for_twin_ptr_, {static_cast<int64_t>(max_tokens), hidden}, bf16_opts);
    y_from_twin_tensor_ = torch::from_blob(y_from_twin_ptr_, {static_cast<int64_t>(max_tokens), hidden}, bf16_opts);
    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_);
    meta_recv_tensor_ = torch::from_blob(meta_recv_ptr_, {1}, i64_opts);
  }

  ~GinTwinExchange() {
    auto dereg = [&](void* ptr, ncclWindow_t win) {
      if (win) ncclCommWindowDeregister(comm_, win);
      if (ptr) ncclMemFree(ptr);
    };
    dereg(fwd_send_ptr_, fwd_send_win_);
    dereg(fwd_recv_ptr_, fwd_recv_win_);
    dereg(y_for_twin_ptr_, y_for_twin_win_);
    dereg(y_from_twin_ptr_, y_from_twin_win_);
    dereg(bwd_fp8_send_ptr_, bwd_fp8_send_win_);
    dereg(bwd_fp8_recv_ptr_, bwd_fp8_recv_win_);
    dereg(meta_recv_ptr_, meta_recv_win_);
    if (has_dev_comm_) ncclDevCommDestroy(comm_, &dev_comm_);
    if (comm_) ncclCommDestroy(comm_);
  }

  torch::Tensor y_for_twin() const {
    return y_for_twin_tensor_;
  }
  torch::Tensor y_from_twin() const {
    return y_from_twin_tensor_;
  }
  torch::Tensor meta_recv() const {
    return meta_recv_tensor_;
  }
  size_t total_win_bytes() const {
    return total_win_bytes_;
  }

  std::string info() const {
    return "deviceApi=" + std::to_string(device_api_support_) + " ginType=" + std::to_string(queried_gin_type_) +
           " railedGinType=" + std::to_string(railed_gin_type_) + " ginConn=" + std::to_string(gin_conn_type_) +
           " gdaki=" + std::to_string(gdaki_supported_) + " proxy=" + std::to_string(proxy_supported_) +
           " ctas=" + std::to_string(num_ctas_) + " fwd_row=" + std::to_string(fwd_row_bytes_) +
           " fp8_row=" + std::to_string(fp8_row_bytes_) +
           " win_mib=" + std::to_string(total_win_bytes_ / (1024 * 1024));
  }

  // --- Forward building blocks ---
  void split_and_pack_fwd(
      torch::Tensor src_ids,
      torch::Tensor dst_loc_ids,
      torch::Tensor x_fp8,
      torch::Tensor x_sf,
      torch::Tensor topk_w,
      int local_lo,
      int local_hi,
      int remote_lo,
      int remote_hi,
      int src_row_start,
      int dst_row_start,
      int count,
      int compute_ctas = 64) {
    if (count <= 0) return;
    const bool src_is_i64 = (src_ids.scalar_type() == torch::kInt64);
    const bool dst_is_i64 = (dst_loc_ids.scalar_type() == torch::kInt64);
    if (!src_is_i64 && src_ids.scalar_type() != torch::kInt32) {
      throw std::runtime_error("split_and_pack_fwd expects int32 or int64 src_ids");
    }
    if (!dst_is_i64 && dst_loc_ids.scalar_type() != torch::kInt32) {
      throw std::runtime_error("split_and_pack_fwd expects int32 or int64 dst_loc_ids");
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    split_and_pack_fwd_kernel<<<pick_grid(count, compute_ctas), 256, 0, stream>>>(
        reinterpret_cast<uint8_t*>(fwd_send_ptr_),
        dst_loc_ids.data_ptr(),
        dst_is_i64,
        src_ids.data_ptr(),
        src_is_i64,
        reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(x_sf.data_ptr()),
        reinterpret_cast<const uint8_t*>(topk_w.data_ptr()),
        local_lo,
        local_hi,
        remote_lo,
        remote_hi,
        src_row_start,
        dst_row_start,
        count,
        hidden_,
        sf_row_bytes_,
        num_topk_,
        fwd_row_bytes_);
    CHECK_CUDA(cudaGetLastError());
  }

  void fwd_rdma_exchange_and_unpack(
      torch::Tensor dst_x,
      torch::Tensor dst_sf,
      torch::Tensor dst_ids,
      torch::Tensor dst_w,
      int send_row_start,
      int recv_row_start,
      int dst_row_start,
      int send_rows,
      int recv_rows,
      int sig_base) {
    const bool is_i64 = (dst_ids.scalar_type() == torch::kInt64);
    if (!is_i64 && dst_ids.scalar_type() != torch::kInt32) {
      throw std::runtime_error("fwd_rdma_exchange_and_unpack expects int32 or int64 dst_ids");
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    gin_fwd_put_wait_unpack_kernel<<<num_ctas_, 256, 0, stream>>>(
        dev_comm_,
        peer_,
        fwd_recv_win_,
        fwd_send_win_,
        reinterpret_cast<const uint8_t*>(fwd_recv_ptr_),
        reinterpret_cast<uint8_t*>(dst_x.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_sf.data_ptr()),
        dst_ids.data_ptr(),
        is_i64,
        reinterpret_cast<uint8_t*>(dst_w.data_ptr()),
        send_row_start,
        recv_row_start,
        dst_row_start,
        send_rows,
        recv_rows,
        hidden_,
        sf_row_bytes_,
        num_topk_,
        fwd_row_bytes_,
        sig_base);
    CHECK_CUDA(cudaGetLastError());
  }

  void split_pack_fwd_rdma_unpack(
      c10::optional<torch::Tensor> src_ids,
      torch::Tensor buf_x,
      torch::Tensor buf_sf,
      torch::Tensor buf_ids,
      torch::Tensor buf_w,
      int local_lo,
      int local_hi,
      int remote_lo,
      int remote_hi,
      int send_row_start,
      int recv_row_start,
      int dst_row_start,
      int send_rows,
      int recv_rows,
      int sig_base) {
    const bool buf_is_i64 = (buf_ids.scalar_type() == torch::kInt64);
    if (!buf_is_i64 && buf_ids.scalar_type() != torch::kInt32) {
      throw std::runtime_error("split_pack_fwd_rdma_unpack expects int32 or int64 buf_ids");
    }
    const void* src_ids_ptr = nullptr;
    bool src_is_i64 = false;
    if (send_rows > 0) {
      if (!src_ids.has_value()) {
        throw std::runtime_error("split_pack_fwd_rdma_unpack requires src_ids when send_rows > 0");
      }
      const auto& s = src_ids.value();
      src_is_i64 = (s.scalar_type() == torch::kInt64);
      if (!src_is_i64 && s.scalar_type() != torch::kInt32) {
        throw std::runtime_error("split_pack_fwd_rdma_unpack expects int32 or int64 src_ids");
      }
      src_ids_ptr = s.data_ptr();
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    gin_split_pack_fwd_put_wait_unpack_kernel<<<num_ctas_, 256, 0, stream>>>(
        dev_comm_,
        peer_,
        fwd_recv_win_,
        fwd_send_win_,
        reinterpret_cast<uint8_t*>(fwd_send_ptr_),
        reinterpret_cast<const uint8_t*>(fwd_recv_ptr_),
        reinterpret_cast<uint8_t*>(buf_x.data_ptr()),
        reinterpret_cast<uint8_t*>(buf_sf.data_ptr()),
        buf_ids.data_ptr(),
        buf_is_i64,
        reinterpret_cast<uint8_t*>(buf_w.data_ptr()),
        src_ids_ptr,
        src_is_i64,
        local_lo,
        local_hi,
        remote_lo,
        remote_hi,
        send_row_start,
        recv_row_start,
        dst_row_start,
        send_rows,
        recv_rows,
        hidden_,
        sf_row_bytes_,
        num_topk_,
        fwd_row_bytes_,
        sig_base);
    CHECK_CUDA(cudaGetLastError());
  }

  void pack_fwd(
      torch::Tensor x_fp8,
      torch::Tensor x_sf,
      torch::Tensor rem_ids_i16,
      torch::Tensor topk_w,
      int src_row_start,
      int dst_row_start,
      int count,
      int compute_ctas = 64) {
    if (count <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    pack_fwd_only_kernel<<<pick_grid(count, compute_ctas), 256, 0, stream>>>(
        reinterpret_cast<uint8_t*>(fwd_send_ptr_),
        reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(x_sf.data_ptr()),
        reinterpret_cast<const uint8_t*>(rem_ids_i16.data_ptr()),
        reinterpret_cast<const uint8_t*>(topk_w.data_ptr()),
        src_row_start,
        dst_row_start,
        count,
        hidden_,
        sf_row_bytes_,
        num_topk_ * 2,
        num_topk_ * 4,
        fwd_row_bytes_);
    CHECK_CUDA(cudaGetLastError());
  }

  void fwd_rdma_exchange(int send_row_start, int dst_row_start, int send_rows, int sig_base) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    gin_put_wait_kernel<<<num_ctas_, 32, 0, stream>>>(
        dev_comm_,
        peer_,
        fwd_recv_win_,
        fwd_send_win_,
        static_cast<size_t>(dst_row_start) * fwd_row_bytes_,
        static_cast<size_t>(send_row_start) * fwd_row_bytes_,
        send_rows,
        fwd_row_bytes_,
        sig_base);
    CHECK_CUDA(cudaGetLastError());
  }

  void unpack_fwd(
      torch::Tensor dst_x,
      torch::Tensor dst_sf,
      torch::Tensor dst_ids,
      torch::Tensor dst_w,
      int src_row_start,
      int dst_row_start,
      int count,
      int compute_ctas = 64) {
    const bool is_i64 = (dst_ids.scalar_type() == torch::kInt64);
    if (!is_i64 && dst_ids.scalar_type() != torch::kInt32) {
      throw std::runtime_error("unpack_fwd expects int32 or int64 dst_ids");
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    unpack_fwd_only_kernel<<<pick_grid(count, compute_ctas), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(fwd_recv_ptr_),
        reinterpret_cast<uint8_t*>(dst_x.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_sf.data_ptr()),
        dst_ids.data_ptr(),
        is_i64,
        reinterpret_cast<uint8_t*>(dst_w.data_ptr()),
        src_row_start,
        dst_row_start,
        count,
        hidden_,
        sf_row_bytes_,
        num_topk_,
        fwd_row_bytes_);
    CHECK_CUDA(cudaGetLastError());
  }

  // --- Backward BF16 building blocks (zero-copy from y_for_twin -> y_from_twin) ---
  void bwd_bf16_rdma_exchange_and_add(
      torch::Tensor out,
      torch::Tensor src_loc,
      c10::optional<torch::Tensor> src_sh,
      int send_row_start,
      int recv_row_start,
      int send_rows,
      int recv_rows,
      int sig_base) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    const __nv_bfloat16* sh_ptr =
        src_sh.has_value() ? reinterpret_cast<const __nv_bfloat16*>(src_sh.value().data_ptr()) : nullptr;
    gin_bwd_bf16_put_wait_add_kernel<<<num_ctas_, 256, 0, stream>>>(
        dev_comm_,
        peer_,
        y_from_twin_win_,
        y_for_twin_win_,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(src_loc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(y_from_twin_ptr_),
        sh_ptr,
        send_row_start,
        recv_row_start,
        send_rows,
        recv_rows,
        hidden_,
        sig_base);
    CHECK_CUDA(cudaGetLastError());
  }

  void bwd_bf16_rdma_exchange(int src_row_start, int dst_row_start, int send_rows, int sig_base) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    const int row_bytes = hidden_ * 2;
    gin_put_wait_kernel<<<num_ctas_, 32, 0, stream>>>(
        dev_comm_,
        peer_,
        y_from_twin_win_,
        y_for_twin_win_,
        static_cast<size_t>(dst_row_start) * row_bytes,
        static_cast<size_t>(src_row_start) * row_bytes,
        send_rows,
        row_bytes,
        sig_base);
    CHECK_CUDA(cudaGetLastError());
  }

  void bwd_bf16_add(
      torch::Tensor out,
      torch::Tensor src_loc,
      c10::optional<torch::Tensor> src_sh,
      int out_row_start,
      int loc_row_start,
      int rem_row_start,
      int sh_row_start,
      int count,
      int compute_ctas = 64) {
    if (count <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    const __nv_bfloat16* sh_ptr =
        src_sh.has_value() ? reinterpret_cast<const __nv_bfloat16*>(src_sh.value().data_ptr()) : nullptr;
    bf16_add_only_kernel<<<pick_grid(count, compute_ctas), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(src_loc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(y_from_twin_ptr_),
        sh_ptr,
        out_row_start,
        loc_row_start,
        rem_row_start,
        sh_row_start,
        count,
        hidden_);
    CHECK_CUDA(cudaGetLastError());
  }

  // --- Backward FP8 group-32 building blocks ---
  void bwd_fp8_quant(torch::Tensor y_bf16, int src_row_start, int dst_row_start, int count, int compute_ctas = 64) {
    if (count <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    fp8_quant_only_kernel<<<pick_grid(count, compute_ctas), 256, 0, stream>>>(
        reinterpret_cast<uint8_t*>(bwd_fp8_send_ptr_),
        reinterpret_cast<const __nv_bfloat16*>(y_bf16.data_ptr()),
        src_row_start,
        dst_row_start,
        count,
        hidden_,
        fp8_row_bytes_);
    CHECK_CUDA(cudaGetLastError());
  }

  void bwd_fp8_rdma_exchange(int send_row_start, int dst_row_start, int send_rows, int sig_base) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    gin_put_wait_kernel<<<num_ctas_, 32, 0, stream>>>(
        dev_comm_,
        peer_,
        bwd_fp8_recv_win_,
        bwd_fp8_send_win_,
        static_cast<size_t>(dst_row_start) * fp8_row_bytes_,
        static_cast<size_t>(send_row_start) * fp8_row_bytes_,
        send_rows,
        fp8_row_bytes_,
        sig_base);
    CHECK_CUDA(cudaGetLastError());
  }

  void bwd_fp8_dequant_add(
      torch::Tensor out,
      torch::Tensor src_loc,
      c10::optional<torch::Tensor> src_sh,
      int out_row_start,
      int loc_row_start,
      int recv_row_start,
      int sh_row_start,
      int count,
      int compute_ctas = 64) {
    if (count <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    const __nv_bfloat16* sh_ptr =
        src_sh.has_value() ? reinterpret_cast<const __nv_bfloat16*>(src_sh.value().data_ptr()) : nullptr;
    fp8_dequant_add_only_kernel<<<pick_grid(count, compute_ctas), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(src_loc.data_ptr()),
        reinterpret_cast<const uint8_t*>(bwd_fp8_recv_ptr_),
        sh_ptr,
        out_row_start,
        loc_row_start,
        recv_row_start,
        sh_row_start,
        count,
        hidden_,
        fp8_row_bytes_);
    CHECK_CUDA(cudaGetLastError());
  }

  void exchange_count(torch::Tensor d_t_loc, int sig_id) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
    gin_exchange_count_kernel<<<1, 32, 0, stream>>>(
        dev_comm_,
        peer_,
        meta_recv_win_,
        reinterpret_cast<const int64_t*>(d_t_loc.data_ptr()),
        reinterpret_cast<int64_t*>(meta_recv_ptr_),
        sig_id);
    CHECK_CUDA(cudaGetLastError());
  }

 private:
  void alloc_and_register(void** ptr, ncclWindow_t* win, size_t nbytes) {
    CHECK_NCCL(ncclMemAlloc(ptr, nbytes));
    CHECK_CUDA(cudaMemset(*ptr, 0, nbytes));
    CHECK_NCCL(ncclCommWindowRegister(comm_, *ptr, nbytes, win, NCCL_WIN_COLL_SYMMETRIC));
  }

  int device_ = 0;
  int my_rank_ = 0;
  int peer_ = 1;
  int max_tokens_ = 0;
  int hidden_ = 0;
  int sf_row_bytes_ = 0;
  int num_topk_ = 0;
  int num_ctas_ = 4;
  bool alloc_fp8_bwd_ = true;
  int fwd_row_bytes_ = 0;
  int fp8_row_bytes_ = 0;
  size_t total_win_bytes_ = 0;

  bool device_api_support_ = false;
  int queried_gin_type_ = 0;
  int railed_gin_type_ = 0;
  int gin_conn_type_ = 0;
  bool gdaki_supported_ = false;
  bool proxy_supported_ = false;
  bool has_dev_comm_ = false;

  ncclComm_t comm_ = nullptr;
  ncclDevComm_t dev_comm_{};

  void* fwd_send_ptr_ = nullptr;
  ncclWindow_t fwd_send_win_ = nullptr;
  void* fwd_recv_ptr_ = nullptr;
  ncclWindow_t fwd_recv_win_ = nullptr;
  void* y_for_twin_ptr_ = nullptr;
  ncclWindow_t y_for_twin_win_ = nullptr;
  void* y_from_twin_ptr_ = nullptr;
  ncclWindow_t y_from_twin_win_ = nullptr;
  void* bwd_fp8_send_ptr_ = nullptr;
  ncclWindow_t bwd_fp8_send_win_ = nullptr;
  void* bwd_fp8_recv_ptr_ = nullptr;
  ncclWindow_t bwd_fp8_recv_win_ = nullptr;
  void* meta_recv_ptr_ = nullptr;
  ncclWindow_t meta_recv_win_ = nullptr;

  torch::Tensor y_for_twin_tensor_;
  torch::Tensor y_from_twin_tensor_;
  torch::Tensor meta_recv_tensor_;
};

static pybind11::bytes get_unique_id() {
  ncclUniqueId uid;
  CHECK_NCCL(ncclGetUniqueId(&uid));
  return pybind11::bytes(reinterpret_cast<const char*>(&uid), sizeof(ncclUniqueId));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("get_unique_id", &get_unique_id);
  pybind11::class_<GinTwinExchange>(m, "GinTwinExchange")
      .def(
          pybind11::init<const std::string&, int, int, int, int, int, int, int, bool>(),
          pybind11::arg("uid_bytes"),
          pybind11::arg("my_rank"),
          pybind11::arg("n_ranks"),
          pybind11::arg("max_tokens"),
          pybind11::arg("hidden"),
          pybind11::arg("sf_row_bytes"),
          pybind11::arg("num_topk"),
          pybind11::arg("num_ctas") = 4,
          pybind11::arg("alloc_fp8_bwd") = true)
      .def("info", &GinTwinExchange::info)
      .def("total_win_bytes", &GinTwinExchange::total_win_bytes)
      .def("y_for_twin", &GinTwinExchange::y_for_twin)
      .def("y_from_twin", &GinTwinExchange::y_from_twin)
      .def("meta_recv", &GinTwinExchange::meta_recv)
      .def(
          "split_and_pack_fwd",
          &GinTwinExchange::split_and_pack_fwd,
          pybind11::arg("src_ids"),
          pybind11::arg("dst_loc_ids"),
          pybind11::arg("x_fp8"),
          pybind11::arg("x_sf"),
          pybind11::arg("topk_w"),
          pybind11::arg("local_lo"),
          pybind11::arg("local_hi"),
          pybind11::arg("remote_lo"),
          pybind11::arg("remote_hi"),
          pybind11::arg("src_row_start"),
          pybind11::arg("dst_row_start"),
          pybind11::arg("count"),
          pybind11::arg("compute_ctas") = 64)
      .def(
          "fwd_rdma_exchange_and_unpack",
          &GinTwinExchange::fwd_rdma_exchange_and_unpack,
          pybind11::arg("dst_x"),
          pybind11::arg("dst_sf"),
          pybind11::arg("dst_ids"),
          pybind11::arg("dst_w"),
          pybind11::arg("send_row_start"),
          pybind11::arg("recv_row_start"),
          pybind11::arg("dst_row_start"),
          pybind11::arg("send_rows"),
          pybind11::arg("recv_rows"),
          pybind11::arg("sig_base"))
      .def(
          "split_pack_fwd_rdma_unpack",
          &GinTwinExchange::split_pack_fwd_rdma_unpack,
          pybind11::arg("src_ids"),
          pybind11::arg("buf_x"),
          pybind11::arg("buf_sf"),
          pybind11::arg("buf_ids"),
          pybind11::arg("buf_w"),
          pybind11::arg("local_lo"),
          pybind11::arg("local_hi"),
          pybind11::arg("remote_lo"),
          pybind11::arg("remote_hi"),
          pybind11::arg("send_row_start"),
          pybind11::arg("recv_row_start"),
          pybind11::arg("dst_row_start"),
          pybind11::arg("send_rows"),
          pybind11::arg("recv_rows"),
          pybind11::arg("sig_base"))
      .def(
          "bwd_bf16_rdma_exchange_and_add",
          &GinTwinExchange::bwd_bf16_rdma_exchange_and_add,
          pybind11::arg("out"),
          pybind11::arg("src_loc"),
          pybind11::arg("src_sh"),
          pybind11::arg("send_row_start"),
          pybind11::arg("recv_row_start"),
          pybind11::arg("send_rows"),
          pybind11::arg("recv_rows"),
          pybind11::arg("sig_base"))
      .def(
          "pack_fwd",
          &GinTwinExchange::pack_fwd,
          pybind11::arg("x_fp8"),
          pybind11::arg("x_sf"),
          pybind11::arg("rem_ids_i16"),
          pybind11::arg("topk_w"),
          pybind11::arg("src_row_start"),
          pybind11::arg("dst_row_start"),
          pybind11::arg("count"),
          pybind11::arg("compute_ctas") = 64)
      .def("fwd_rdma_exchange", &GinTwinExchange::fwd_rdma_exchange)
      .def(
          "unpack_fwd",
          &GinTwinExchange::unpack_fwd,
          pybind11::arg("dst_x"),
          pybind11::arg("dst_sf"),
          pybind11::arg("dst_ids_i32"),
          pybind11::arg("dst_w"),
          pybind11::arg("src_row_start"),
          pybind11::arg("dst_row_start"),
          pybind11::arg("count"),
          pybind11::arg("compute_ctas") = 64)
      .def("bwd_bf16_rdma_exchange", &GinTwinExchange::bwd_bf16_rdma_exchange)
      .def(
          "bwd_bf16_add",
          &GinTwinExchange::bwd_bf16_add,
          pybind11::arg("out"),
          pybind11::arg("src_loc"),
          pybind11::arg("src_sh"),
          pybind11::arg("out_row_start"),
          pybind11::arg("loc_row_start"),
          pybind11::arg("rem_row_start"),
          pybind11::arg("sh_row_start"),
          pybind11::arg("count"),
          pybind11::arg("compute_ctas") = 64)
      .def(
          "bwd_fp8_quant",
          &GinTwinExchange::bwd_fp8_quant,
          pybind11::arg("y_bf16"),
          pybind11::arg("src_row_start"),
          pybind11::arg("dst_row_start"),
          pybind11::arg("count"),
          pybind11::arg("compute_ctas") = 64)
      .def("bwd_fp8_rdma_exchange", &GinTwinExchange::bwd_fp8_rdma_exchange)
      .def(
          "bwd_fp8_dequant_add",
          &GinTwinExchange::bwd_fp8_dequant_add,
          pybind11::arg("out"),
          pybind11::arg("src_loc"),
          pybind11::arg("src_sh"),
          pybind11::arg("out_row_start"),
          pybind11::arg("loc_row_start"),
          pybind11::arg("recv_row_start"),
          pybind11::arg("sh_row_start"),
          pybind11::arg("count"),
          pybind11::arg("compute_ctas") = 64)
      .def("exchange_count", &GinTwinExchange::exchange_count);
}
