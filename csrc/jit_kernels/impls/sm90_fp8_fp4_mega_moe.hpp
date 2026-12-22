#pragma once

#include <format>
#include <torch/torch.h>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "runtime_utils.hpp"

#include <deep_gemm/comm/dynamic_migration.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/layout/sm90_fp8_fp4_mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../heuristics/sm90_fp8_fp4_mega_moe.hpp"

namespace deep_gemm {

// ----------------------------------------------------------------------------
// ============================================================================
// SM90 (Hopper) FP8 MegaMoE host runtime
// ----------------------------------------------------------------------------
// SM90 counterpart of `sm100_fp8_fp4_mega_moe` in `sm100_fp8_fp4_mega_moe_inference.hpp`.
// The device kernel lives in `deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh`.
//
// Differences from SM100 path:
//   * FP8 activations; routed weights are FP8 or software-decoded MXFP4.
//   * Activation SFs are float: per-128 K in L1 and per-128 or per-64 K in L2.
//     FP8 weights use block-(128, 128) float SFs; MXFP4 uses per-K32 UE8M0
//     offsets and per-expert float secondary scales.
//   * No tensor memory: WGMMA accumulators are register-resident.
//   * Cluster size is at most 2 (TMA multicast on B); no 2-CTA UMMA.
// ============================================================================

struct SM90MigrationLaunch {
    comm::DynamicMigrationParams<> params{};
    int slots, block_m, native_ring_tokens;
};

class SM90FP8FP4MegaMoERuntime final {
public:
    struct Args {
        // Templated arguments
        int num_max_tokens_per_rank;
        int hidden, intermediate_hidden;
        int num_experts, num_topk;
        int num_ranks;
        float activation_clamp;
        bool fast_math;
        int epilogue_registers;
        bool reuse_accum_as_final;
        bool l2_arrival_counter;
        bool l2_epilogue_requires_full_sync;
        bool half_l2_cd;
        int num_ring_tokens;
        MegaMoESM90FP8FP4Config config;

        // Runtime arguments
        void* y;
        int* cumulative_local_expert_recv_stats;
        int num_tokens;
        int num_tokens_bound;
        layout::SymBuffer<> sym_buffer_ptrs;
        // L2 activation SF K granularity, 128 or 64
        int l2_act_sf_k;
        bool pdl;
        bool pull_eager_publish;

        // Tensormaps for activations and weights. Weight scale factors use
        // block (128, 128) quantization and are loaded by the math warpgroup
        // directly from global memory (no TMA descriptor required).
        CUtensorMap tensor_map_l1_acts;
        CUtensorMap tensor_map_l1_acts_sf;
        CUtensorMap tensor_map_l1_weights;
        const float* l1_weights_sf;
        CUtensorMap tensor_map_l1_output;
        CUtensorMap tensor_map_l2_acts;
        CUtensorMap tensor_map_l2_acts_sf;
        CUtensorMap tensor_map_l2_weights;
        const float* l2_weights_sf;
        // MXFP4 weights only (nullptr on the FP8 path): processed relative-UE8M0 SFB and per-expert FP32 secondary
        const uint8_t* l1_mxfp4_sfb;
        const float* l1_mxfp4_secondary;
        const uint8_t* l2_mxfp4_sfb;
        const float* l2_mxfp4_secondary;
        // MXFP4 tiled weight layout only (decode modes 3..7): raw pointers to the [E, N / 256, K / 128, 16 KiB] payloads
        const uint8_t* l1_mxfp4_tiled_w;
        const uint8_t* l2_mxfp4_tiled_w;

        // Launch configuration
        deep_jit::cuda::LaunchOptions options;
        const SM90MigrationLaunch* migration;
        const CUtensorMap* borrowed_maps;
    };

    static void compile_and_launch(const std::string& tag, const Args& args) {
        auto code = std::format(R"(
#include <deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_fp4_mega_moe_impl<
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}{}
    >);
}};
)",
    args.num_max_tokens_per_rank,
    args.hidden,
    args.intermediate_hidden,
    args.num_experts,
    args.num_topk,
    args.config.num_experts_per_wave,
    args.config.block_m,
    args.config.block_n,
    args.config.block_k,
    args.config.num_max_pool_tokens,
    args.config.num_padded_sf_pool_tokens,
    args.config.num_ring_tokens,
    args.config.num_stages,
    args.config.num_dispatch_threads,
    args.config.num_non_epilogue_threads,
    args.config.num_epilogue_threads,
    args.options.grid_dim->x,
    args.num_ranks,
    to_string(args.activation_clamp),
    args.fast_math ? "true" : "false",
    args.epilogue_registers,
    args.reuse_accum_as_final ? "true" : "false",
    args.l2_arrival_counter ? "true" : "false",
    args.l2_epilogue_requires_full_sync ? "true" : "false",
    args.half_l2_cd ? "true" : "false",
    args.config.cluster_size,
    args.config.multicast_on_b ? "true" : "false",
    args.config.l2_lag_units,
    args.config.l2_cd_passes,
    args.l2_act_sf_k,
    args.config.l2_stage_mode,
    args.pdl ? "true" : "false",
    args.config.early_combine,
    args.config.pull_publish_batch,
    args.pull_eager_publish ? "true" : "false",
    args.config.mxfp4_weights ? "true" : "false",
    args.config.mxfp4_expanded_buffers,
    args.config.mxfp4_decode_mode,
    args.config.mxfp4_swap_ab ? "true" : "false",
    args.config.split_k_max_tokens,
    args.config.split_k_half1_sixteenths,
    args.config.mxfp4_preexpanded ? "true" : "false",
    args.migration ? std::format(", {}, {}", args.migration->slots, args.migration->native_ring_tokens) : "");
        if (args.migration)
            code = "#define DG_SM90_DYNAMIC_MIGRATION 1\n" + code;
        // Metadata collection by CTA0 is validated for this bounded EP8 Flash shape.
        // num_tokens_bound must cover the local row count on every peer.
        const int dispatch_cta_rows = (args.config.num_dispatch_threads / 32) * (32 / args.num_topk);
        const bool head_shape = args.num_tokens == 1 or args.num_tokens == 2 or
            args.num_tokens == 4 or args.num_tokens == 8;
        const bool head_only = !args.migration && args.num_max_tokens_per_rank == 4096 and
            args.options.grid_dim->x == 78 and args.num_tokens_bound > 0 and
            args.num_tokens_bound == args.num_tokens and head_shape and
            args.num_tokens <= dispatch_cta_rows and
            args.config.mxfp4_weights and args.config.mxfp4_decode_mode == 4 and args.config.mxfp4_swap_ab and
            args.num_ranks == 8 and args.num_experts == 256 and args.num_topk == 6 and
            args.hidden == 4096 and args.intermediate_hidden == 2048 and
            args.config.block_m == 64 and args.config.block_n == 256 and args.config.block_k == 128 and
            args.l2_act_sf_k == 128 and args.config.l2_lag_units == 0 and args.config.cluster_size == 1;
        if (head_only)
            code = "#define DG_SM90_ROUTED_HEADONLY 1\n" + code;
        const auto kernel = jit->compile(tag, code);

        // Match the device entry point argument order.
        const auto launch = [&](const auto&... extra) {
            jit->launch(
            kernel, args.options,
            args.y,
            args.cumulative_local_expert_recv_stats,
            args.num_tokens,
            args.sym_buffer_ptrs,
            args.tensor_map_l1_acts,
            args.tensor_map_l1_acts_sf,
            args.tensor_map_l1_weights,
            args.l1_weights_sf,
            args.tensor_map_l1_output,
            args.tensor_map_l2_acts,
            args.tensor_map_l2_acts_sf,
            args.tensor_map_l2_weights,
            args.l2_weights_sf,
            args.l1_mxfp4_sfb,
            args.l1_mxfp4_secondary,
            args.l2_mxfp4_sfb,
            args.l2_mxfp4_secondary,
            args.l1_mxfp4_tiled_w,
            args.l2_mxfp4_tiled_w, extra...);
        };
        if (args.migration) {
            const auto* maps = args.borrowed_maps;
            launch(args.migration->params, maps[0], maps[1], maps[2], maps[3]);
        } else {
            launch();
        }
    }
};

static void sm90_fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens,
    const int& l2_act_sf_gran_k,
    const float& activation_clamp,
    const bool& fast_math,
    const int& num_tokens_bound = 0,
    const int& l2_lag_encoded = -1,
    // MXFP4 routed weights: l1/l2_weights are packed int8 [E, N, K/2] and the *_weights_sf arguments are ignored
    const std::optional<std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>>& mxfp4_scales = std::nullopt,
    // MXFP4: the caller's split-K hint (one global token; heuristics get_mega_moe_config_sm90_fp8_fp4)
    const bool& split_k_hint = false,
    const bool& mxfp4_preexpanded = false,
    const SM90MigrationLaunch* migration = nullptr
) {
    const bool mxfp4_weights = mxfp4_scales.has_value();
    // Tiled MXFP4 weights select decode modes 3..7; row-major weights keep modes 0..2.
    const bool mxfp4_tiled = mxfp4_weights and l1_weights.dim() == 4;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const int q = migration ? migration->slots : 0;
    const int local_slots = num_experts_per_rank + q;
    const auto num_max_pool_tokens_h = get_num_max_pool_tokens_sm90_fp8_fp4(
        num_ranks, num_max_tokens_per_rank, num_topk, local_slots);
    // SF pools are sized by the data pool (ring capacity when ringing), so the
    // padded token count must be derived from the same base as the allocation
    // side in `get_symm_buffer_size_for_sm90_fp8_fp4_mega_moe`.
    const int num_data_pool_tokens =
        num_ring_tokens == 0 ? num_max_pool_tokens_h : num_ring_tokens;
    const int num_padded_sf_pool_tokens = get_num_padded_sf_pool_tokens_sm90_fp8_fp4(num_data_pool_tokens);
    DG_HOST_ASSERT(static_cast<int>(l1_acts_sf.size(0)) == num_padded_sf_pool_tokens);

    // Heuristics
    const auto config = get_mega_moe_config_sm90_fp8_fp4(
        num_ranks, num_experts, local_slots,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden, num_padded_sf_pool_tokens, l2_act_sf_gran_k,
        num_ring_tokens, num_tokens_bound, l2_lag_encoded, mxfp4_weights, mxfp4_tiled, split_k_hint, mxfp4_preexpanded, q);
    DG_HOST_ASSERT(!q || config.block_m == migration->block_m);
    // Register-A instances declare the compile-time stage loop for both GEMMs.
    // Reject an empty round before JIT kernel instantiation hits its static assertion.
    if (mxfp4_weights and config.mxfp4_swap_ab and config.mxfp4_decode_mode >= 4 and
        (hidden / config.block_k < config.num_stages or intermediate_hidden / config.block_k < config.num_stages))
        DG_HOST_UNREACHABLE(std::format(
            "SM90 MXFP4 register-A requires H/block_k and I/block_k >= pipeline stages; "
            "got H={}, I={}, block_k={}, stages={}",
            hidden, intermediate_hidden, config.block_k, config.num_stages));
    DG_HOST_ASSERT(not mxfp4_preexpanded or (mxfp4_weights and mxfp4_tiled and
        config.block_m == 128 and config.block_n == 256 and config.block_k == 128 and
        config.num_epilogue_threads == 256 and config.cluster_size == 1 and
        config.mxfp4_decode_mode == 3 and config.mxfp4_expanded_buffers == 2 and
        not config.mxfp4_swap_ab and l2_act_sf_gran_k == 128));
    // a BLOCK_M outside the SM90 candidate set would index SF rows past the pool sized above
    DG_HOST_ASSERT(is_candidate_block_m_sm90_fp8_fp4(config.block_m) and
                   config.num_padded_sf_pool_tokens >= (num_data_pool_tokens / config.block_m) * align(config.block_m, 128));
    const int default_epilogue_registers =
        config.num_epilogue_threads == 512 ? 112 : 0;
    const int epilogue_registers = default_epilogue_registers;
    if (epilogue_registers > 0) {
        const int dispatch_registers =
            config.num_epilogue_threads == 512 ? 32 : 48;
        const int non_epilogue_registers =
            config.num_epilogue_threads == 512 ? 24 : 40;
        const int mixed_role_threads = config.num_dispatch_threads % 128;
        DG_HOST_ASSERT(dispatch_registers * (config.num_dispatch_threads - mixed_role_threads) +
                       non_epilogue_registers * (config.num_non_epilogue_threads - mixed_role_threads) +
                       2 * mixed_role_threads * std::max(dispatch_registers, non_epilogue_registers) +
                       epilogue_registers * config.num_epilogue_threads <= 64512);
    }
    const bool reuse_accum_as_final = config.block_m == 128;
    const bool default_split_mn_barrier_opt =
        config.block_m == 128 and config.block_n == 256 and
        (config.num_epilogue_threads == 512 or config.num_epilogue_threads == 256);
    const bool decode_split_n_path =
        config.block_m == 64 and config.num_epilogue_threads == 256;
    const bool decode_split_n_bn256 =
        decode_split_n_path and config.block_n == 256;
    const bool decode_l2_counter =
        decode_split_n_bn256 and num_tokens >= 4 and num_tokens <= 128;
    const bool l2_arrival_counter =
        default_split_mn_barrier_opt or decode_l2_counter;
    const bool l2_epilogue_requires_full_sync =
        not l2_arrival_counter;
    // Tensormap construction
    // Acts/weights: standard 2D TMA descriptors (FP8 K-major).
    // Activation SF: per-128 channel float for L1, per-128 or per-64 K for L2 (MN-major, no swizzle). Weight SF: raw float pointer.
    constexpr int kGranK = 128;
    DG_HOST_ASSERT(l2_act_sf_gran_k == 64 or l2_act_sf_gran_k == 128);
    const int kL2ActsSFGranK = l2_act_sf_gran_k;
    DG_HOST_ASSERT(static_cast<int>(l2_acts_sf.size(1)) == intermediate_hidden / kL2ActsSFGranK);
    DG_HOST_ASSERT(static_cast<int>(l1_acts.size(0)) == num_data_pool_tokens);
    DG_HOST_ASSERT(num_data_pool_tokens == config.num_ring_tokens);
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden, num_data_pool_tokens,
                                                     config.block_k, config.block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        config.num_padded_sf_pool_tokens, hidden,
                                                        config.block_m, kGranK,
                                                        1, 0);
    const int weight_tma_block_n = config.block_n > 256 ? 256 : config.block_n;
    // MXFP4: the packed [E * N, K/2] int8 payload is moved as raw bytes (UINT8 descriptor over K/2, 64 B box rows, SWIZZLE_64B),
    // which the kernel's decoder un-swizzles; the FP8 path keeps its E4M3 K-major descriptor
    const auto make_weight_desc = [&](const torch::Tensor& w, const int& shape_k, const int& shape_n) {
        // (the tiled layout is moved by bulk copies; its descriptor is built over the same bytes but never used)
        if (mxfp4_weights)
            return make_tma_2d_desc(w.view(torch::kUInt8), shape_k / 2, shape_n, config.block_k / 2, weight_tma_block_n,
                                    shape_k / 2, config.block_k / 2);
        return make_tma_2d_desc(w, shape_k, shape_n, config.block_k, weight_tma_block_n,
                                static_cast<int>(w.stride(-2)), config.swizzle_weights_mode);
    };
    CUtensorMap borrowed_maps[4];
    if (migration) {
        const auto& p = migration->params;
        for (int layer = 0; layer < 2; ++layer) {
            const int shape_k = layer ? intermediate_hidden : hidden;
            const int shape_n = layer ? hidden : 2 * intermediate_hidden;
            for (int bank = 0; bank < 2; ++bank) {
                auto* base = static_cast<uint8_t*>(p.peer_banks[rank_idx]) + bank * p.bank_stride_bytes;
                auto& map = borrowed_maps[2 * layer + bank];
                if (mxfp4_tiled) {
                    map = {};
                } else {
                    auto w = torch::from_blob(base + p.plane_offsets[2 * layer],
                        {q * shape_n, shape_k / (mxfp4_weights ? 2 : 1)}, l1_weights.options());
                    map = make_weight_desc(w, shape_k, q * shape_n);
                }
            }
        }
    }
    const auto tensor_map_l1_weights = make_weight_desc(l1_weights, hidden, num_experts_per_rank * intermediate_hidden * 2);
    // L1 output (post-SwiGLU FP8): N is halved. The correctness path stages
    // this tile in plain row-major SMEM before the TMA store. Later L2 TMA
    // loads may still swizzle from this row-major global buffer into their own
    // SMEM tile.
    // The usual TMA store is issued per warpgroup, each writing a `WG_BLOCK_M`
    // row tile from its own SMEM offset. The m64n128 2-WG split-N decode path is
    // different: both warpgroups stage one joint 64-column L1-output tile and a
    // single warpgroup issues the combined store, so the descriptor must cover
    // the full block_m x (block_n / 2) tile.
    const int num_epilogue_warpgroups_h = config.num_epilogue_threads / 128;
    const bool split_n_warpgroups =
        config.block_m == 64 and num_epilogue_warpgroups_h > 1 and
        config.block_n % num_epilogue_warpgroups_h == 0 and
        (config.block_n / num_epilogue_warpgroups_h == 64 or
         config.block_n / num_epilogue_warpgroups_h == 128);
    const bool split_mn_warpgroups =
        config.block_m == 128 and config.block_n == 256 and num_epilogue_warpgroups_h == 4;
    const int wg_split_m = split_n_warpgroups ? 1 :
        (split_mn_warpgroups ? 2 : num_epilogue_warpgroups_h);
    const int wg_split_n = split_n_warpgroups ? num_epilogue_warpgroups_h :
        (split_mn_warpgroups ? 2 : 1);
    DG_HOST_ASSERT(wg_split_m * wg_split_n == num_epilogue_warpgroups_h);
    const auto combine_smem_bytes = get_sm90_fp8_fp4_pre_barrier_smem_size_for_combine(hidden, config);
    if (not layout::is_sm90_fp8_fp4_moe_combine_vectorization_legal(
            static_cast<uint32_t>(hidden),
            static_cast<uint32_t>(config.num_epilogue_threads / 32),
            combine_smem_bytes,
            split_mn_warpgroups))
        DG_HOST_UNREACHABLE(
            "SM90 FP8/FP4 MegaMoE hidden size is incompatible with the selected combine vectorization");
    if (mxfp4_weights and decode_split_n_path) {
        const auto num_combine_warps = config.num_epilogue_threads / 32;
        const auto num_chunks = layout::get_sm90_fp8_fp4_moe_combine_num_chunks(
            hidden, num_combine_warps, combine_smem_bytes, split_mn_warpgroups);
        const auto hidden_bytes = hidden * layout::kSM90FP8FP4CombineElemBytes;
        const auto chunk_bytes = hidden_bytes / num_chunks;
        const auto slice_bytes = layout::get_sm90_mxfp4_combine_slice_bytes(
            hidden, num_topk, num_combine_warps, chunk_bytes);
        if (hidden_bytes % slice_bytes != 0 or num_topk * slice_bytes > chunk_bytes)
            DG_HOST_UNREACHABLE(std::format(
                "SM90 MXFP4 decode combine requires each chunk to hold topk slices; "
                "got chunk_bytes={}, topk={}, slice_bytes={}", chunk_bytes, num_topk, slice_bytes));
        const auto sfa_bytes_per_stage = align(
            (kL2ActsSFGranK == config.block_k ? 1 : 2) * config.block_m * static_cast<int>(sizeof(float)), 128);
        const auto sfb_bytes_per_stage = config.mxfp4_preexpanded ? 0 : config.block_n * (config.block_k / 32);
        const auto worklist_bytes = layout::get_sm90_fp8_fp4_moe_combine_worklist_bytes(
            num_max_tokens_per_rank, runtime->get_num_sms(), num_combine_warps);
        const auto available_bytes = config.num_stages * (sfa_bytes_per_stage + sfb_bytes_per_stage);
        if (worklist_bytes > static_cast<uint64_t>(available_bytes))
            DG_HOST_UNREACHABLE(std::format(
                "SM90 MXFP4 decode combine requires the work list to fit retired SFA/SFB stages; "
                "got required_bytes={}, available_bytes={}", worklist_bytes, available_bytes));
    }
    const int wg_block_m = config.block_m / wg_split_m;
    const int wg_block_n = config.block_n / wg_split_n;
    const int wg_l1_out_block_n = wg_block_n / 2;
    const bool split_n_shares_sf =
        split_n_warpgroups and wg_l1_out_block_n < kL2ActsSFGranK;
    // The L1 fp8 output tile is staged in the TMA SWIZZLE_128B layout when a warpgroup's staging row is exactly 128 bytes;
    // the descriptor must use the layout the kernel stages (the kernel derives the same condition, kL1OutSwizzled).
    const int l1_output_swizzle_mode =
        (wg_l1_out_block_n == 128 and not split_n_shares_sf) ? 128 : 0;
    const int l1_output_box_n = split_n_shares_sf ? config.block_n / 2 : wg_l1_out_block_n;
    const int l1_output_box_m = split_n_shares_sf ? config.block_m : wg_block_m;
    const auto tensor_map_l1_output = make_tma_2d_desc(l2_acts,
                                                       intermediate_hidden, num_data_pool_tokens,
                                                       l1_output_box_n, l1_output_box_m,
                                                       static_cast<int>(l2_acts.stride(-2)),
                                                       l1_output_swizzle_mode);
    const auto tensor_map_l2_acts = make_tma_2d_desc(l2_acts,
                                                     intermediate_hidden, num_data_pool_tokens,
                                                     config.block_k, config.block_m,
                                                     static_cast<int>(l2_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        config.num_padded_sf_pool_tokens, intermediate_hidden,
                                                        config.block_m, kL2ActsSFGranK,
                                                        1, 0);
    const auto tensor_map_l2_weights = make_weight_desc(l2_weights, intermediate_hidden, num_experts_per_rank * hidden);

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();

    // Programmatic dependent launch: a launch that carries the attribute must run the instantiation with the matching griddepcontrol
    // wait + trigger (the wait-less cubin could read the pre-dispatch outputs before they are flushed); calls of at most
    // kSm90FP8FP4PdlMaxTokens tokens per rank take the attribute on their own.
    const int rule_tokens_per_rank = sm90_fp8_fp4_rule_tokens_per_rank(num_tokens, num_tokens_bound);
    // Honour the global PDL setting from DeepJIT.
    const bool pdl = !q && (jit->default_launch_options.enable_pdl.value_or(false) or rule_tokens_per_rank <= kSm90FP8FP4PdlMaxTokens);

    const bool pull_eager_publish = config.pull_publish_batch == 1 and rule_tokens_per_rank <= kSm90FP8FP4PullEagerMaxTokens;

    // Launch
    const auto num_sms = runtime->get_num_sms();
    const SM90FP8FP4MegaMoERuntime::Args args = {
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .hidden = hidden, .intermediate_hidden = intermediate_hidden,
        .num_experts = num_experts, .num_topk = num_topk,
        .num_ranks = num_ranks,
        .activation_clamp = activation_clamp,
        .fast_math = fast_math,
        .epilogue_registers = epilogue_registers,
        .reuse_accum_as_final = reuse_accum_as_final,
        .l2_arrival_counter = l2_arrival_counter,
        .l2_epilogue_requires_full_sync = l2_epilogue_requires_full_sync,
        .half_l2_cd = config.half_l2_cd,
        .num_ring_tokens = num_ring_tokens,
        .config = config,
        .y = y.data_ptr(),
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats_ptr,
        .num_tokens = num_tokens,
        .num_tokens_bound = num_tokens_bound,
        .sym_buffer_ptrs = layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        .l2_act_sf_k = kL2ActsSFGranK,
        .pdl = pdl,
        .pull_eager_publish = pull_eager_publish,
        .tensor_map_l1_acts = tensor_map_l1_acts,
        .tensor_map_l1_acts_sf = tensor_map_l1_acts_sf,
        .tensor_map_l1_weights = tensor_map_l1_weights,
        .l1_weights_sf = mxfp4_weights ? nullptr : l1_weights_sf.data_ptr<float>(),
        .tensor_map_l1_output = tensor_map_l1_output,
        .tensor_map_l2_acts = tensor_map_l2_acts,
        .tensor_map_l2_acts_sf = tensor_map_l2_acts_sf,
        .tensor_map_l2_weights = tensor_map_l2_weights,
        .l2_weights_sf = mxfp4_weights ? nullptr : l2_weights_sf.data_ptr<float>(),
        .l1_mxfp4_sfb = mxfp4_weights ? std::get<0>(*mxfp4_scales).data_ptr<uint8_t>() : nullptr,
        .l1_mxfp4_secondary = mxfp4_weights ? std::get<1>(*mxfp4_scales).data_ptr<float>() : nullptr,
        .l2_mxfp4_sfb = mxfp4_weights ? std::get<2>(*mxfp4_scales).data_ptr<uint8_t>() : nullptr,
        .l2_mxfp4_secondary = mxfp4_weights ? std::get<3>(*mxfp4_scales).data_ptr<float>() : nullptr,
        .l1_mxfp4_tiled_w = mxfp4_tiled ? static_cast<const uint8_t*>(l1_weights.data_ptr()) : nullptr,
        .l2_mxfp4_tiled_w = mxfp4_tiled ? static_cast<const uint8_t*>(l2_weights.data_ptr()) : nullptr,
        // Match the launch attribute to the kernel's griddepcontrol instructions.
        .options = deep_jit::cuda::LaunchOptions{
            .num_smem_bytes = config.smem_size,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(config.cluster_size, 1, 1),
            .enable_pdl = pdl,
        },
        .migration = migration,
        .borrowed_maps = migration ? borrowed_maps : nullptr,
    };
    SM90FP8FP4MegaMoERuntime::compile_and_launch("sm90_fp8_fp4_mega_moe", args);
}

} // namespace deep_gemm
