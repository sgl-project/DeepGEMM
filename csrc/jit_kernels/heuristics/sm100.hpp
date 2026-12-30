#pragma once

#include "../../runtime/runtime.hpp"

#include <algorithm>
#include <limits>
#include <cute/arch/mma_sm100_desc.hpp>
// Reuse some types in the JIT modules
#include <deep_gemm/common/types.cuh>

#include "common.hpp"
#include "runtime.hpp"
#include "utils.hpp"
#include "../../utils/exception.hpp"

namespace deep_gemm {

struct SM107ArchSpec {
    static constexpr int oversized_smem_capacity = 334848;

    static bool is_current() { return jit->device.get_arch_pair() == std::make_pair(10, 7); }
};

// The SM10x arch the JIT compiles kernels for (`__CUDA_ARCH__` on device), which an older NVCC
// can leave at the `100f` family on CC 10.3 / 10.7 devices
static SM10xArch get_sm10x_arch() {
    const auto arch = jit->default_compiler_options.arch.value_or("");
    if (arch.starts_with("107"))
        return SM10xArch::SM107;
    if (arch.starts_with("103"))
        return SM10xArch::SM103;
    return SM10xArch::SM100;
}

struct SM100ArchSpec {
    static constexpr int smem_capacity = 232448;

    static std::pair<int, int> get_sf_uttcp_aligned_block_sizes(
        const int& block_m, const int& block_n, const MmaKind& mma_kind) {
        constexpr int num_utccp_aligned_elems = 128;
        switch (mma_kind) {
            case MmaKind::BF16: return {0, 0};
            case MmaKind::MXFP8FP4: return {align(block_m, num_utccp_aligned_elems), align(block_n, num_utccp_aligned_elems)};
            case MmaKind::MXFP4: return {align(block_m, num_utccp_aligned_elems), align(block_n, num_utccp_aligned_elems)};
            case MmaKind::NVFP4: return {align(block_m, num_utccp_aligned_elems), align(block_n, num_utccp_aligned_elems)};
            default: DG_HOST_UNREACHABLE("Unknown dtype");
        }
    }

    static std::vector<Layout> get_layout_candidates(const GemmDesc& desc) {
        // Block K is always in a fixed manner
        const int block_k = 128 * 8 / get_num_element_bits(desc.get_mma_kind());

        // Always enable swap A/B (and multicasting if possible) for m-grouped GEMMs
        if (desc.gemm_type == GemmType::MGroupedContiguous or
            desc.gemm_type == GemmType::MGroupedContiguousWithPsumLayout or
            desc.gemm_type == GemmType::MGroupedMasked) {
            const bool swap_ab = true;
            const auto block_n = 128;
            const auto block_m = heuristics_runtime->get_mk_alignment_for_contiguous_layout();
            const auto cluster_m = 1;
            const auto cluster_n = ceil_div(desc.n, block_n) % 2 == 0 and desc.num_sms % 2 == 0 ? 2 : 1;
            const auto layout = Layout{swap_ab, block_m, block_n, block_k, cluster_m, cluster_n};
            std::vector<Layout> candidates = {layout};
            return candidates;
        }

        // Large K-major batched projections benefit from the deeper non-overlapped
        // pipeline. Keep overlapping tiles for smaller/shallow projections and MN-major B.
        const bool prefer_batched_nonoverlap =
            desc.gemm_type == GemmType::Batched and
            desc.a_dtype == torch::kFloat8_e4m3fn and desc.b_dtype == torch::kFloat8_e4m3fn and
            desc.cd_dtype == torch::kBFloat16 and not desc.with_accumulation and
            desc.major_a == cute::UMMA::Major::K and desc.major_b == cute::UMMA::Major::K and
            desc.m >= 8192 and desc.n <= 1024 and desc.k >= 2048 and desc.max_gran_k == 128;
        // This mixed-format FP32 accumulation family also favors the deeper pipeline.
        // BF16 output, other layouts, and deeper K retain the overlapping-tile gains.
        const bool prefer_mixed_nonoverlap =
            desc.gemm_type == GemmType::Normal and
            desc.a_dtype == torch::kFloat8_e4m3fn and desc.b_dtype == kPackedFP4 and
            desc.cd_dtype == torch::kFloat and desc.with_accumulation and desc.cd_n_contiguous and
            desc.major_a == cute::UMMA::Major::MN and desc.major_b == cute::UMMA::Major::MN and
            desc.m >= 8192 and desc.n == 4096 and desc.k == 1536;
        const bool prefer_nonoverlap = prefer_batched_nonoverlap or prefer_mixed_nonoverlap;

        // Enumerate all candidates
        std::vector<Layout> candidates;
        std::vector<Layout> preferred_candidates;
        for (int swap_ab = 0; swap_ab < 2; ++ swap_ab) {
            // Block M/N candidates
            std::vector<int> block_m_candidates;
            std::vector<int> block_n_candidates;
            if (swap_ab) {
                int step = std::lcm(16, heuristics_runtime->get_block_m_multiple_of());
                int end = 256;
                for (int i = step; i <= end; i += step)
                    block_m_candidates.push_back(i);

                // TODO: consider other block N
                block_n_candidates = {128};
            } else {
                // NOTES: smaller block M can avoid TMA L2 OOB bound
                // TODO: consider block M = 256
                if (desc.m <= 32) block_m_candidates = {32};
                else if (desc.m <= 64) block_m_candidates = {64};
                else block_m_candidates = {128};

                // Small block size for small shape
                if (16 % heuristics_runtime->get_block_n_multiple_of() == 0)
                    block_n_candidates.push_back(16);
                int step = std::lcm(32, heuristics_runtime->get_block_n_multiple_of());
                // For small K, fewer store blocks improve store/compute overlap and reduce epilogue bottleneck
                int end = desc.k <= 256 ? 128 : 256;
                for (int i = step; i <= end; i += step)
                    block_n_candidates.push_back(i);
            }

            for (int cluster_m = 1; cluster_m <= 2; ++ cluster_m) {
                // After swapping, layout A/D can only do on cluster N
                if (swap_ab == 1 and cluster_m > 1)
                    continue;

                for (int cluster_n = 1; cluster_n <= 2; ++ cluster_n) {
                    // We only support cluster 2
                    if (cluster_m * cluster_n > 2)
                        continue;

                    // Only support layout A/D
                    if (swap_ab == 0 and cluster_n > 1)
                        continue;

                    // SM count must be divisible
                    if (desc.num_sms % (cluster_m * cluster_n) != 0)
                        continue;

                    for (int block_m: block_m_candidates) {
                        // Ensure large swizzle sizes (32B swizzle yields poor performance)
                        const auto swizzle_a_requirement = desc.a_dtype == kPackedFP4 ? 128 : 64;
                        // Enforce swizzle alignment for MN major; otherwise check base MMA shape
                        const auto load_block_m_requirement = desc.major_a == cute::UMMA::Major::MN ? swizzle_a_requirement : 8;
                        if ((block_m / cluster_n) % load_block_m_requirement != 0)
                            continue;

                        // Shape must be divisible for multicast
                        if (ceil_div(desc.m, block_m) % cluster_m != 0)
                            continue;

                        for (int block_n: block_n_candidates) {
                            // Ensure large swizzle sizes (32B swizzle yields poor performance)
                            const auto swizzle_b_requirement = desc.b_dtype == kPackedFP4 ? 128 : 64;
                            // Enforce swizzle alignment for MN major; otherwise check base MMA shape
                            const auto load_block_n_requirement = desc.major_b == cute::UMMA::Major::MN ? swizzle_b_requirement : 8;
                            if ((block_n / cluster_m) % load_block_n_requirement != 0)
                                continue;

                            // Shape must be divisible for multicast
                            if (ceil_div(desc.n, block_n) % cluster_n != 0)
                                continue;

                            // SwapAB requires block N is layout A/D' UMMA M
                            constexpr int layout_ad_m = 128;
                            if (swap_ab and block_n != layout_ad_m)
                                continue;

                            // Check tensor memory capacity
                            const auto [sf_block_m, sf_block_n] = get_sf_uttcp_aligned_block_sizes(block_m, block_n, desc.get_mma_kind());
                            const auto sf_granularity = get_sf_gran_k(desc.get_mma_kind());
                            const auto tmem_sf_cols = sf_granularity ?
                                (sf_block_m + sf_block_n) * (block_k / (sf_granularity * 4)) / 32 : sf_granularity;
                            const auto umma_n = swap_ab ? block_m : block_n;
                            if (umma_n + tmem_sf_cols > 512)
                                continue;

                            const auto layout = Layout{swap_ab, block_m, block_n, block_k, cluster_m, cluster_n};

                            // When neither A nor B is MN major, 128B swizzle is always feasible
                            if (desc.major_a == cute::UMMA::Major::K or desc.major_b == cute::UMMA::Major::K) {
                                const auto storage_config = get_storage_config(desc, layout);
                                if (storage_config.swizzle_a_mode != 128 or storage_config.swizzle_b_mode != 128)
                                    continue;
                            }

                            candidates.push_back(layout);
                            if (prefer_nonoverlap and 2 * umma_n + tmem_sf_cols <= 512)
                                preferred_candidates.push_back(layout);
                        }
                    }
                }
            }
        }

        // Explicit block-size constraints may leave only overlapping layouts available.
        if (not preferred_candidates.empty())
            candidates = std::move(preferred_candidates);

        // Dynamic FP8 output requires the physical store atom to own complete per-32 SF groups
        if (desc.cd_dtype == torch::kFloat8_e4m3fn) {
            const auto owns_partial_sf_groups = [&](const Layout& layout) {
                const auto store_block_n = layout.swap_ab ? layout.block_n :
                    get_storage_config(desc, layout).swizzle_cd_mode;
                return store_block_n % 32 != 0;
            };
            candidates.erase(std::remove_if(candidates.begin(), candidates.end(), owns_partial_sf_groups),
                             candidates.end());
        }

        DG_HOST_ASSERT(not candidates.empty());
        return candidates;
    }

    static StorageConfig get_storage_config(const GemmDesc& desc, const Layout& layout) {
        constexpr int layout_ad_m = 128;
        constexpr int umma_step_n = 16;

        // Load/store block sizes (w/o consideration of swizzling atoms, w/ consideration of loop atoms)
        const auto load_block_m = layout.block_m / layout.cluster_n;
        const auto load_block_n = layout.block_n / layout.cluster_m;
        const auto store_block_m = layout.swap_ab ? umma_step_n : std::min(layout_ad_m, layout.block_m);
        const auto store_block_n = layout.block_n;

        // Decide swizzling by the inner dim
        const int pack_factor = desc.get_smem_pack_factor();
        const int swizzle_mode_a = get_swizzle_mode(
            (desc.major_a == cute::UMMA::Major::K ? layout.block_k : load_block_m) / pack_factor,
            c10::elementSize(desc.a_dtype));
        const int swizzle_mode_b = get_swizzle_mode(
            (desc.major_b == cute::UMMA::Major::K ? layout.block_k : load_block_n) / pack_factor,
            c10::elementSize(desc.b_dtype));
        const auto swizzle_mode_cd = get_swizzle_mode(
            store_block_n, c10::elementSize(desc.cd_dtype));

        return {
            load_block_m, load_block_n,
            store_block_m, store_block_n,
            swizzle_mode_a, swizzle_mode_b, swizzle_mode_cd
        };
    }

    static int get_num_tma_store_stages(const GemmDesc& desc, const Layout& layout, const int smem_cd_per_stage,
                                         const int num_stages_double_store, const int num_stages_single_store) {
        // Single-buffered stores pace output traffic and free SMEM for input staging.
        if (layout.swap_ab)
            return 2;

        if (is_k_grouped_contiguous(desc.gemm_type)) {
            const int num_k_blocks_per_group = desc.k / std::max(desc.num_groups, 1) / layout.block_k;
            const int min_k_blocks = desc.cd_dtype != torch::kFloat ? 16 :
                                     desc.with_accumulation ? 24 : 32;
            return desc.get_mma_kind() != MmaKind::BF16 and num_k_blocks_per_group >= min_k_blocks ? 1 : 2;
        }

        const int num_k_blocks = ceil_div(desc.get_expected_k(), layout.block_k);
        const int num_store_blocks = layout.block_m * layout.block_n * c10::elementSize(desc.cd_dtype) / smem_cd_per_stage;
        const int min_k_blocks = num_store_blocks <= 4 ? 8 : 24;
        const int num_waves = get_layout_info(desc, layout).num_waves;
        // Beyond 6 * min_k_blocks, only trade double-buffered TMA stores for an extra mainloop stage
        // when the double-store pipeline is shallow (<= 5 stages) and multi-wave execution amortizes store drain.
        const bool relax_k_cap = num_waves >= 4 and num_stages_double_store <= 5;
        return std::min(num_stages_single_store, num_k_blocks) > num_stages_double_store and
               num_waves > 1 and
               num_k_blocks >= min_k_blocks and
               (relax_k_cap or num_k_blocks <= 6 * min_k_blocks) ? 1 : 2;
    }

    static PipelineConfig get_pipeline_config(const GemmDesc& desc, const Layout& layout, const StorageConfig& storage_config) {
        constexpr int kNumMaxStages = 32;

        // C/D per store stage
        const int smem_cd_per_stage = layout.swap_ab ? storage_config.store_block_m * storage_config.store_block_n * c10::elementSize(desc.cd_dtype)
                                                    : storage_config.store_block_m * storage_config.swizzle_cd_mode;

        // TODO: remove SF barriers for BF16 GEMMs
        // A/B-and-SF-transpose full, SF-TMA full, empty, and tensor memory full/empty/overlap barriers
        // NOTES: some shapes may only have 1 epilogue stage, but we still allocate space for 2 stages
        // NOTES: the last barrier is for tensor core utilization control
        const int smem_barriers = kNumMaxStages * 8 * 3 + 2 * 8 * 3 + 8;

        // Tensor memory pointer
        const int smem_tmem_ptr = 4;

        // Calculate A/B per stages
        const int pack_factor = desc.get_smem_pack_factor();
        const int smem_a_per_stage = storage_config.load_block_m * layout.block_k * c10::elementSize(desc.a_dtype) / pack_factor;
        const int smem_b_per_stage = storage_config.load_block_n * layout.block_k * c10::elementSize(desc.b_dtype) / pack_factor;

        // Calculate SF A/B per stages
        int smem_sfa_per_stage = 0;
        int smem_sfb_per_stage = 0;
        if (desc.kernel_type == KernelType::Kernel1D1D) {
            const auto [sf_block_m, sf_block_n] = get_sf_uttcp_aligned_block_sizes(
                layout.block_m, layout.block_n, desc.get_mma_kind());
            smem_sfa_per_stage = sf_block_m * layout.block_k / 32;
            smem_sfb_per_stage = sf_block_n * layout.block_k / 32;
        }

        // Input depths for the output-stage selector
        const int smem_per_stage = smem_a_per_stage + smem_b_per_stage + smem_sfa_per_stage + smem_sfb_per_stage;
        const int smem_fixed = smem_barriers + smem_tmem_ptr;
        const int num_stages_double_store = std::min((smem_capacity - smem_fixed - smem_cd_per_stage * 2) / smem_per_stage, kNumMaxStages);
        const int num_stages_single_store = std::min((smem_capacity - smem_fixed - smem_cd_per_stage) / smem_per_stage, kNumMaxStages);

        // C/D for TMA stores
        const int num_tma_store_stages = get_num_tma_store_stages(desc, layout, smem_cd_per_stage, num_stages_double_store, num_stages_single_store);
        const int smem_cd = smem_cd_per_stage * num_tma_store_stages;
        const int num_stages = num_tma_store_stages == 1 ? num_stages_single_store : num_stages_double_store;
        const int smem_extra = smem_cd + smem_fixed;
        return {
            smem_extra + num_stages * smem_per_stage,
            num_stages,
            num_tma_store_stages
        };
    }

    static LaunchConfig get_launch_config(const GemmDesc& desc, const Layout& layout) {
        return {
            desc.num_sms,
            layout.get_cluster_size(),
            256,
            32, 128, 128, 128
        };
    }

    static LayoutInfo get_layout_info(const GemmDesc& desc, const Layout& layout) {
        const auto m_blocks = ceil_div(desc.get_expected_m(), layout.block_m);
        const auto n_blocks = ceil_div(desc.get_expected_n(), layout.block_n);
        const auto num_blocks = m_blocks * n_blocks * desc.get_expected_num_groups();
        const auto num_waves = ceil_div(num_blocks, desc.num_sms);
        const auto num_last_blocks = num_blocks % desc.num_sms;
        const auto last_wave_util = num_last_blocks == 0 ? desc.num_sms : num_last_blocks;
        const int num_effective_m_blocks =
            (num_waves == 1 and desc.gemm_type == GemmType::Normal and
             desc.kernel_type == KernelType::Kernel1D1D and
             desc.get_expected_m() >= 64 and desc.get_expected_m() <= 256 and
             desc.get_expected_n() >= 4096)
            ? ceil_div(m_blocks, layout.cluster_m) : 0;

        // Estimate per-SM work across waves for multi-wave large-tile 1D1D Normal GEMMs:
        // K-scaled mainloop cost (tile compute area + TMA perimeter) plus epilogue store serialization
        // (proportional to TMA store atom count) and fixed wave drain overhead.
        int64_t num_cycles = 0;
        int64_t padded_area = 0;
        const int64_t tile_area = static_cast<int64_t>(layout.block_m) * layout.block_n;
        if (desc.gemm_type == GemmType::Normal and desc.kernel_type == KernelType::Kernel1D1D and
            num_waves >= 4 and tile_area >= 128 * 192) {
            const int64_t tile_perim = static_cast<int64_t>(layout.block_m) + layout.block_n;
            const int64_t num_k_blocks = ceil_div(desc.get_expected_k(), layout.block_k);
            const auto storage_config = get_storage_config(desc, layout);
            const int64_t cd_elem_size = static_cast<int64_t>(c10::elementSize(desc.cd_dtype));
            const int64_t smem_cd_per_stage = layout.swap_ab
                ? static_cast<int64_t>(storage_config.store_block_m) * storage_config.store_block_n * cd_elem_size
                : static_cast<int64_t>(storage_config.store_block_m) * storage_config.swizzle_cd_mode;
            const int64_t num_store_blocks = (tile_area * cd_elem_size) / smem_cd_per_stage;
            const int64_t num_store_m_iters = ceil_div(layout.block_m, storage_config.store_block_m);
            const int64_t mainloop_per_k = tile_area + 64 * tile_perim;
            const int64_t epilogue_cost = (num_store_blocks + num_store_m_iters) * 2048 + 65536;
            num_cycles = static_cast<int64_t>(num_waves) * (num_k_blocks * mainloop_per_k + epilogue_cost);
            padded_area = (static_cast<int64_t>(m_blocks) * layout.block_m) *
                          (static_cast<int64_t>(n_blocks) * layout.block_n);
        }
        return {num_waves, last_wave_util, num_cycles, layout, num_effective_m_blocks, padded_area};
    }

    static void tune_layout(const GemmDesc& desc, Layout& layout) {
        if (desc.gemm_type != GemmType::Normal or desc.kernel_type != KernelType::Kernel1D1D or
            not desc.cd_n_contiguous)
            return;

        const int64_t l2_bytes = runtime->get_l2_cache_size();
        if (l2_bytes <= 0)
            return;

        const int64_t m = desc.get_expected_m();
        const int64_t n = desc.get_expected_n();
        const int64_t k = desc.get_expected_k();
        const int m_blocks = ceil_div(static_cast<int>(m), layout.block_m);
        const int n_blocks = ceil_div(static_cast<int>(n), layout.block_n);
        const int num_waves = ceil_div(m_blocks * n_blocks, desc.num_sms);
        if (num_waves <= 1)
            return;

        // If the write-only output tensor D alone exceeds L2 capacity, it cannot provide
        // inter-kernel L2 hits and only evicts reused input tiles during the GEMM.
        const int64_t d_bytes = m * n * static_cast<int64_t>(c10::elementSize(desc.cd_dtype));
        if (not desc.with_accumulation and d_bytes >= l2_bytes)
            layout.evict_first_d = true;

        // Hardware-parameterized L2 working-set rasterization: minimize full HBM rescans
        // of the streaming operand while keeping the reused operand inside L2.
        const int cluster_size = layout.get_cluster_size();
        const bool is_multicast_on_a = layout.cluster_n > 1;
        int def_g = 8, min_usage = std::numeric_limits<int>::max();
        for (const int cand : {8, 16}) {
            const int usage = is_multicast_on_a ?
                cand * layout.block_n + ceil_div(desc.num_sms, cand) * layout.block_m :
                cand * layout.block_m + ceil_div(desc.num_sms, cand) * layout.block_n;
            if (usage < min_usage)
                min_usage = usage, def_g = cand;
        }

        const int pack_factor = desc.get_smem_pack_factor();
        const int64_t sf_bytes = desc.max_gran_k > 0 ? ceil_div(k, static_cast<int64_t>(desc.max_gran_k)) : 0;
        const int64_t row_bytes_a = (k * static_cast<int64_t>(c10::elementSize(desc.a_dtype))) / pack_factor + sf_bytes;
        const int64_t col_bytes_b = (k * static_cast<int64_t>(c10::elementSize(desc.b_dtype))) / pack_factor + sf_bytes;
        const int64_t a_total = m * row_bytes_a;
        const int64_t b_total = n * col_bytes_b;
        const int64_t l2_hot = (l2_bytes * 7) / 20;

        if (not is_multicast_on_a) {
            // Grouping along M, streaming B across N: widen M-group up to the effective
            // L2 hot-set capacity (35% of L2) only when B itself is large enough to risk
            // L2 eviction (> 20% of L2) and the working set exceeds L2 capacity, and widening
            // strictly reduces full HBM rescans of B.
            const bool l2_overflow = b_total > l2_bytes / 5 and
                ((a_total + b_total > l2_bytes / 2) or (a_total + b_total + d_bytes > l2_bytes));
            const int64_t blk_a_bytes = std::max<int64_t>(1, static_cast<int64_t>(layout.block_m) * row_bytes_a);
            const int g_cap = static_cast<int>(std::min<int64_t>(64, l2_hot / blk_a_bytes));
            if (l2_overflow and g_cap >= def_g and n_blocks >= 16 and m_blocks > def_g) {
                const int min_scans = ceil_div(m_blocks, g_cap);
                if (min_scans < ceil_div(m_blocks, def_g)) {
                    const int g_bal = align(ceil_div(m_blocks, min_scans), cluster_size);
                    // Quantize to a small discrete palette to prevent JIT cache bloat across dynamic M.
                    int chosen = def_g;
                    for (const int p : {16, 24, 32, 48, 64}) {
                        if (p >= g_bal and p <= g_cap and p % cluster_size == 0) {
                            chosen = p;
                            break;
                        }
                    }
                    if (ceil_div(m_blocks, chosen) < ceil_div(m_blocks, def_g))
                        layout.num_1d_blocks_per_group = chosen;
                }
            }
        } else {
            // Grouping along N (swap_ab), sweeping all M-blocks of A: only narrow N-group when
            // combined inputs exceed L2 hot-set capacity (otherwise B cannot evict A) while A itself
            // fits in L2 and is smaller than B, keeping >= 2 concurrent groups per die.
            if (a_total + b_total > l2_hot and a_total <= (l2_bytes * 2) / 5 and b_total > a_total and m_blocks >= 6) {
                const int target = ceil_div(desc.num_sms, 4 * m_blocks);
                for (const int p : {2, 4, 8}) {
                    if (p >= target and p < def_g and p % cluster_size == 0) {
                        layout.num_1d_blocks_per_group = p;
                        break;
                    }
                }
            }
        }
    }

    // A regular comparator
    static bool compare(const LayoutInfo& a, const LayoutInfo& b) {
        // Single wave is always better
        if ((a.num_waves == 1 or b.num_waves == 1) and a.num_waves != b.num_waves)
            return a.num_waves < b.num_waves;

        // Small-M single-wave 1D1D: minimize effective M-blocks, then maximize SM utilization
        if (a.num_effective_m_blocks > 0 and b.num_effective_m_blocks > 0) {
            if (a.num_effective_m_blocks != b.num_effective_m_blocks)
                return a.num_effective_m_blocks < b.num_effective_m_blocks;
            if (a.last_wave_util != b.last_wave_util)
                return a.last_wave_util > b.last_wave_util;
        }

        // Doing multicast is better
        if (a.layout.get_cluster_size() != b.layout.get_cluster_size())
            return a.layout.get_cluster_size() > b.layout.get_cluster_size();

        // Multi-wave large-tile 1D1D: minimize estimated per-SM work, then padding waste
        if (a.num_cycles > 0 and b.num_cycles > 0) {
            if (a.num_cycles != b.num_cycles)
                return a.num_cycles < b.num_cycles;
            if (a.padded_area != b.padded_area)
                return a.padded_area < b.padded_area;
        }

        // Smaller number of waves is better
        if (a.num_waves != b.num_waves)
            return a.num_waves < b.num_waves;

        // Larger last wave utilization is better
        if (a.last_wave_util != b.last_wave_util)
            return a.last_wave_util > b.last_wave_util;

        // More stages is better
        // Same block M, smaller block N is better
        // Same block N, smaller block M is better
        if (a.layout.block_m + a.layout.block_n != b.layout.block_m + b.layout.block_n)
            return a.layout.block_m + a.layout.block_n < b.layout.block_m + b.layout.block_n;

        // Less shared memory C/D, more stages is better
        return a.layout.block_m * a.layout.block_n < b.layout.block_m * b.layout.block_n;
    }
};

} // namespace deep_gemm
