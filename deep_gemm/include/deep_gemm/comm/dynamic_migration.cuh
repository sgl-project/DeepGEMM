#pragma once

#include <stdint.h>

namespace deep_gemm::comm {

// Host and device share this POD. Only the planner advances epoch. All offsets
// refer to the beginning of a plane in a single bank, not to a packed expert.
template <uint32_t kMaxRanks = 16>
struct DynamicMigrationParams {
    void* peer_banks[kMaxRanks];
    uint32_t* peer_ready[kMaxRanks];
    uint64_t bank_stride_bytes, plane_offsets[4], plane_expert_bytes[4];
    const void* src_planes[4];
    const int32_t *fast, *cuts, *send_meta;
    uint32_t* send_done;
    const uint64_t* planned_recv;
    const uint32_t* epoch_ptr;
    const int32_t* global_hist;
    const float *borrowed_l1_secondary, *borrowed_l2_secondary;
};

struct MigrationHistogram {
    int* local;
    int experts;
};

struct MigrationPeers {
    int* hist[16];
    uint32_t* ready[16];
};

#ifdef __CUDACC__
__device__ __forceinline__ void wait_migration_epoch(const uint32_t* ptr, uint32_t epoch) {
    uint32_t observed;
    do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(observed) : "l"(ptr) : "memory");
    } while (observed != epoch);
}

__device__ __forceinline__ bool last_migration_worker(uint32_t* done, uint32_t count) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(done) : "memory");
    return old == count - 1;
}

__device__ __forceinline__ void publish_migration_epoch(uint32_t* ptr, uint32_t epoch) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(epoch) : "memory");
}

// A separate, non-PDL launch orders the local histogram before this CTA.
// A peer's tight row may start off a vector boundary when G is not a multiple of four.
template <int R, int G>
__device__ __forceinline__ void publish_migration_histogram(
    const MigrationPeers& peers, const int* local, int rank, uint32_t epoch) {
    const int row = int(epoch & 1u) * R + rank;
    constexpr int chunks = (G + 3) / 4;
    for (int i = threadIdx.x; i < R * chunks; i += blockDim.x) {
        const int peer = i / chunks, chunk = i % chunks;
        int* dst = peers.hist[peer] + row * G;
        if constexpr (G % 4 == 0) {
            reinterpret_cast<uint4*>(dst)[chunk] = reinterpret_cast<const uint4*>(local)[chunk];
        } else {
            const int first = min(G, (-row * G) & 3);
            const int end = first + (G - first) / 4 * 4;
            const int j = first + 4 * chunk;
            if (j < end)
                *reinterpret_cast<uint4*>(dst + j) =
                    make_uint4(local[j], local[j+1], local[j+2], local[j+3]);
            if (!chunk) {
                for (int k = 0; k < first; ++k) dst[k] = local[k];
                for (int k = end; k < G; ++k) dst[k] = local[k];
            }
        }
    }
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < R)
        publish_migration_epoch(peers.ready[threadIdx.x] + row, epoch);
}

template <int R, int G, int Q>
__global__ void dynamic_migration_plan_kernel(
    const int* global_hist, const uint32_t* hist_ready, int* local_hist,
    const __grid_constant__ MigrationPeers peers,
    uint32_t* epoch_ptr, int* fast, int* cuts, uint64_t* planned_recv, int* send_meta,
    uint32_t* send_done, const float* all_secondary, float* borrowed_secondary, int rank, int block_m) {
    static_assert(R >= 2 && R <= 16 && G % R == 0 && (Q == 2 || Q == 4));
    constexpr int N = G / R, S = N + Q, T = R * Q;
    constexpr unsigned all = 0xffffffffu;
    const int tid = threadIdx.x;
    const uint32_t epoch = *epoch_ptr + 1, bank = epoch & 1;
    const bool was_bypass = send_meta[1] != 0;
    publish_migration_histogram<R,G>(peers, local_hist, rank, epoch);
    if (tid < R)
        wait_migration_epoch(hist_ready + bank * R + tid, epoch);
    __syncthreads();
    const int* hist = global_hist + bank * R * G;
    uint64_t* recv = planned_recv + bank * R * S;
    __shared__ int rows[G], rem[G], mask[G], first[G], last[G];
    __shared__ int source[T], target[T], end[T], link[T];
    __shared__ int native[R], used[R], bypass;

    for (int e = tid; e < G; e += blockDim.x) {
        int n = 0;
        #pragma unroll
        for (int r = 0; r < R; ++r) n += hist[r * G + e];
        rows[e] = n;
        rem[e] = (n + block_m - 1) / block_m;
        mask[e] = 0;
        first[e] = last[e] = -1;
        // Only previously split experts can have nonzero cut records. A
        // populated record always has a positive exclusive end. Preserve
        // canonical unused entries without clearing G * R * 3 words.
        if (!was_bypass) {
            int* old = cuts + e * R * 3;
            for (int j = 0; j < R && old[3*j] != 0; ++j)
                old[3*j] = old[3*j+1] = old[3*j+2] = 0;
        }
    }
    for (int i = tid; i < T * 3; i += blockDim.x) send_meta[2 + i] = 0;
    for (int i = tid; i < T; i += blockDim.x) {
        recv[i / Q * S + N + i % Q] = 0;
        send_done[i] = 0;
    }
    if (tid < R) used[tid] = 0;
    if (borrowed_secondary && tid < 2 * Q) borrowed_secondary[bank * 2 * Q + tid] = 0;
    __syncthreads();

    const int lane = tid & 31;
    for (int d = tid / 32; d < R; d += blockDim.x / 32) {
        int subtotal = 0;
        for (int i = lane; i < N; i += 32) subtotal += rem[d * N + i];
        const int total = __reduce_add_sync(all, subtotal);
        if (!lane) native[d] = total;
    }
    __syncthreads();

    if (tid < 32) {
        int load = lane < R ? native[lane] : 0;
        const int ideal = (__reduce_add_sync(all, load) + R - 1) / R;
        const bool skip = __reduce_max_sync(all, load) - ideal <= 1;
        if (!lane) bypass = skip;
        int step = 0;
        for (; !skip && step < T; ++step) {
            // Deterministic ties prefer the lower rank, then the lower expert.
            const int hot = __reduce_max_sync(all, lane < R ? load * R + R - 1 - lane : -1);
            const int cold = __reduce_min_sync(all, lane < R && used[lane] < Q ? load * R + lane : 0x7fffffff);
            // Never let either endpoint cross ideal. In particular a full
            // receiver cannot become a donor even when other slots run out.
            if (cold == 0x7fffffff || hot / R <= ideal || cold / R >= ideal) break;
            const int d = R - 1 - hot % R, r = cold % R;
            const int want = min(hot / R - ideal, ideal - cold / R);
            int best = 0;
            for (int i = lane; i < N; i += 32) {
                const int e = d * N + i;
                if (!(mask[e] & (1 << r)) && rem[e] > 0)
                    best = max(best, rem[e] * N + N - 1 - i);
            }
            const int win = __reduce_max_sync(all, best);
            if (!win) break;
            const int e = d * N + N - 1 - win % N, take = min(win / N, want);
            if (!lane) {
                source[step] = e;
                target[step] = r * S + N + used[r]++;
                native[d] -= take;
                const int prev = last[e];
                end[step] = min((prev < 0 ? 0 : end[prev]) + take * block_m, rows[e]);
                link[step] = -1;
                if (prev < 0) first[e] = step;
                else link[prev] = step;
                last[e] = step;
                mask[e] |= 1 << r;
                rem[e] -= take;
            }
            load += (lane == r ? take : 0) - (lane == d ? take : 0);
            __syncwarp();
        }
        if (!lane) {
            int count = 0;
            int* tasks = send_meta + 2;
            for (int i = 0; i < step; ++i) {
                if (source[i] / N != rank) continue;
                const int dst = target[i] / S;
                int t = count++;
                while (t > 0 && native[tasks[3 * t - 2]] > native[dst]) {
                    for (int j = 0; j < 3; ++j) tasks[3*t+j] = tasks[3*t-3+j];
                    --t;
                }
                tasks[3*t] = source[i] % N;
                tasks[3*t+1] = dst;
                tasks[3*t+2] = target[i] % S - N;
            }
            send_meta[0] = count;
            send_meta[1] = skip;
        }
    }
    __syncthreads();

    // A uniform plan has no cuts. Copy each owner's column range directly,
    // with the borrowed lanes already empty, including on an empty rank.
    if (bypass) {
        for (int i = tid; i < G; i += blockDim.x) {
            recv[(i / N) * S + i % N] = hist[(i / N) * G + rank * N + i % N];
            if (!was_bypass) fast[i] = i;
            local_hist[i] = 0;
        }
        __syncthreads();
        if (!tid) *epoch_ptr = epoch;
        return;
    }

    // Intersect each source interval with the ordered moves and native tail.
    for (int e = tid; e < G; e += blockDim.x) {
        int prefix = 0;
        for (int r = 0; r < rank; ++r) prefix += hist[r * G + e];
        const int limit = prefix + hist[rank * G + e];
        const int home = (e / N) * S + e % N;
        int base = 0, parts = 0, single = home;
        for (int idx = first[e]; ; idx = link[idx]) {
            const int hi = idx < 0 ? rows[e] : end[idx];
            const int dest = idx < 0 ? home : target[idx];
            if (dest / S == rank) {
                const int slot = dest % S;
                int p = 0;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int next = p + hist[r * G + e];
                    recv[r * S + slot] = max(0, min(next, hi) - max(p, base));
                    p = next;
                }
                if (borrowed_secondary && slot >= N) {
                    float* s = borrowed_secondary + bank * 2 * Q + slot - N;
                    s[0] = all_secondary[2 * e];
                    s[Q] = all_secondary[2 * e + 1];
                }
            }
            const int a = max(base, prefix), b = min(hi, limit);
            if (a < b) {
                single = dest;
                if (first[e] >= 0) {
                    int* cut = cuts + 3 * (e * R + parts);
                    cut[0] = b - prefix;
                    cut[1] = a - prefix;
                    cut[2] = dest;
                }
                ++parts;
            }
            if (idx < 0) break;
            base = hi;
        }
        fast[e] = parts > 1 ? -(e * R + 1) : single;
        local_hist[e] = 0;
    }
    __syncthreads();
    if (!tid) *epoch_ptr = epoch;
}

template <int R, int N, int Q>
__device__ __forceinline__ void route_cut_lookup(
    const DynamicMigrationParams<>& p, uint32_t expert, uint32_t offset,
    uint32_t& rank, uint32_t& slot, uint32_t& index) {
    index = offset;
    int dst = p.fast[expert];
    if (dst < 0) {
        const int* cut = p.cuts + (-dst - 1) * 3;
        for (int i = 0; i < R - 1 && offset >= cut[0]; ++i) cut += 3;
        index -= cut[1];
        dst = cut[2];
    }
    rank = dst / (N + Q);
    slot = dst % (N + Q);
}

template <int Q>
__device__ __forceinline__ int owner_push_expert_weights(
    const DynamicMigrationParams<>& p, uint32_t worker, uint32_t workers,
    uint32_t bank, uint32_t epoch, int task) {
    const int* meta = p.send_meta + 2 + 3 * task;
    const int expert = meta[0], dst = meta[1], slot = meta[2];
    const uint32_t lane = threadIdx.x & 31;
    auto* dest = static_cast<uint8_t*>(p.peer_banks[dst]) + bank * p.bank_stride_bytes;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t bytes = p.plane_expert_bytes[i];
        const auto* src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(p.src_planes[i]) + expert * bytes);
        auto* out = reinterpret_cast<uint4*>(dest + p.plane_offsets[i] + slot * bytes);
        for (uint32_t j = worker * 32 + lane; j < bytes / 16; j += workers * 32) {
            uint4 v;
            asm volatile("ld.global.L1::evict_first.v4.b32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + j) : "memory");
            asm volatile("st.global.L1::evict_first.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "l"(out + j), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    __syncwarp();
    if (!lane && last_migration_worker(p.send_done + task, workers))
        publish_migration_epoch(p.peer_ready[dst] + bank * Q + slot, epoch);
    return task + 1 < p.send_meta[0] ? task + 1 : -1;
}
#endif
} // namespace deep_gemm::comm
