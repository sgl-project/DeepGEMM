# Fused SM90 MegaMoE with MXFP4 weights

This path runs dispatch, L1 GEMM, SwiGLU and activation quantization, L2 GEMM,
and NVLink combine in one persistent kernel. Activations use FP8 E4M3 with
per-128 FP32 scales. Routed weights use packed E2M1, K32 UE8M0 scales, and one
FP32 secondary scale per local expert.

## Provenance

This SGL integration ports the implementation by
[AIExplorer7 in DeepGEMM PR #473](https://github.com/deepseek-ai/DeepGEMM/pull/473),
at `724a799bd04382732df8ba73611b4a2702879ac6`, to the SGL `dev` branch.
The fused kernel, layouts, scheduling, and baseline benchmarks originate from
that contribution. The port adds SGL's `TORCH_LIBRARY` bindings and preserves
the existing non-fused API defaults.

The fused SM90 FP8 infrastructure is derived from
[PR #440](https://github.com/deepseek-ai/DeepGEMM/pull/440), specifically
`8cf8180fe6f97eb65ee6638a14a21497cc1cb5e0`, and adapted to the current `nv_dev`
DeepJIT runtime in #473. This port includes that infrastructure and does not
require #440 to merge separately.

The MXFP4 format handling and software decoder build on
[PR #411](https://github.com/deepseek-ai/DeepGEMM/pull/411), specifically
`5d32216686b982a39eabccca9419af430a60cfc2`, whose SM90 implementation references
Humming. The PRMT/LUT decoder and the idea of small-M swapAB are prior work;
the tiled register-operand pipeline and specialized split-M tails in #473
extend those foundations in the #440-derived fused kernel.
Processed tensors are private kernel payloads: reprocess the
checkpoint weights with this implementation rather than assuming another
implementation's processed triples are interchangeable.

The port also retains #473's small-M source-metadata optimization: CTA0 handles
metadata for sufficiently small bounded workloads, avoiding the corresponding
multi-CTA collection synchronization.

## API

The fused APIs are provided by SGL's `TORCH_LIBRARY` build. The pybind build
retains its existing non-fused APIs.

Existing SM90 non-fused APIs keep their defaults. Select the fused buffer
explicitly, and request tiled weights for the optimized MXFP4 path:

```python
import torch
import deep_gemm

# group: initialized torch.distributed ProcessGroup
# packed_l1: [local_experts, 2 * intermediate, hidden // 2], int8/uint8
# scales_l1: [local_experts, 2 * intermediate, hidden // 32], UE8M0
# packed_l2: [local_experts, hidden, intermediate // 2], int8/uint8
# scales_l2: [local_experts, hidden, intermediate // 32], UE8M0
w1, w2 = deep_gemm.transform_weights_for_fp8_mxfp4_fused_mega_moe_sm90(
    (packed_l1, scales_l1), (packed_l2, scales_l2), layout='tiled')
buf = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
    group, num_experts, capacity_per_rank, topk, hidden, intermediate,
    fused=True)
# Before each call, populate buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights.
# y.shape[0] defines this rank's active row count.
y = torch.empty((local_rows, hidden), dtype=torch.bfloat16, device='cuda')
deep_gemm.fp8_mxfp4_mega_moe(y, w1, w2, buf,
    num_tokens_bound=common_rows_bound)
# Complete outstanding work before releasing the collective buffer.
torch.cuda.synchronize()
buf.destroy()
```

`num_experts` is global and divisible by the process-group size. `capacity_per_rank`
is allocation capacity. `num_tokens_bound` is an optional common upper bound
covering the active row count on **every** rank; omitting it uses capacity.
A rank's row count cannot by itself establish a valid peer bound. All ranks
must use compatible allocation and schedule parameters.

Small-shape support also depends on the selected pipeline and combine layout.
Register-A instances require both GEMMs to have at least as many K blocks as
pipeline stages. Decode combine must fit one selected slice per top-k slot in
each chunk. Configurations violating these checks are rejected before JIT compilation;
there is no single minimum hidden size independent of top-k and the schedule.

The transform validates the processed relative scale offsets once at load
time: every offset must be in `[1, 12]`. Raw checkpoint UE8M0 exponents are
not valid processed offsets. If you load or concatenate processed triples
yourself, call `deep_gemm.mega.mxfp4.validate_mxfp4_mega_moe_weights(w1, w2)`
once afterward, before inference or Graph capture. Keep the prepared weights
immutable during inference. Launch wrappers only validate metadata; they do
not read scale values or synchronize the GPU on every call.

## Optional expanded-weight reuse

Large-M calls can expand each local expert once before MegaMoE, then reuse its
FP8 weights across M tiles. The packed MXFP4 weights remain resident. The caller
provides two contiguous FP8 buffers with shapes `(*packed.shape[:3], 32768)`;
the corresponding packed tiled buffer ends in `16384`. Expansion preserves the
MXFP4 scale chain; it does not quantize the model to a different weight format.

```python
expanded = tuple(
    torch.empty((*weights[0].shape[:3], 32768),
                dtype=torch.float8_e4m3fn, device=weights[0].device)
    for weights in (w1, w2)
)
# Repeat for each layer invocation, including inside CUDA Graph capture.
deep_gemm.expand_mxfp4_mega_moe_weights(w1, w2, expanded)
deep_gemm.fp8_mxfp4_mega_moe(
    y, w1, w2, buf, num_tokens_bound=common_rows_bound,
    preexpanded_weights=expanded)
```

This is opt-in and currently requires the tiled split-M M128/N256/K128 path,
two math warpgroups, and per-K128 L2 activation scales. Unsupported schedules
are rejected. Omitting `preexpanded_weights` retains the packed path.

To skip inactive experts, allocate an int32 mask of `num_experts` entries.
`build_mxfp4_mega_moe_expert_mask(topk_ids, mask)` clears and rebuilds it from
contiguous int32 **physical** expert IDs; negative and out-of-range IDs are
ignored. Union the mask with `torch.distributed.all_reduce(..., op=MAX)` on the
same EP group before calling `expand_mxfp4_mega_moe_weights` with
`active_mask=mask, expert_offset=rank * local_experts`. Unmarked output remains
untouched and must not be consumed by the current routes.

The caller owns the outputs and must order expansion before consumption, and
consumption before any overwrite. One pair of buffers can serve sequential
layers on the same stream; cross-stream reuse needs explicit dependencies.
For H4096/I2048 and 72 local experts, the pair occupies 1.6875 GiB per GPU.
Masking reduces expansion traffic, not this reserved capacity.

Reproduce a four-rank 32K-input comparison with random weights and fixed routes:

```bash
for reuse in none full mask; do
  python sgl_deep_gemm/tests/bench_sm90_fused_mega_moe.py \
    --impl pr440_mxfp4 --np 4 --m 8192 --epr 72 --topk 8 \
    --layout tiled --bound --graph --include-pre-dispatch \
    --reuse "$reuse" --iters 20 --reps 3
done
```

This timing includes BF16 input preparation, mask construction and EP union
when requested, expansion, and fused MegaMoE. Weight transformation and buffer
allocation stay outside capture. Compare `max_rank_us` across implementations.

The optional keyword `split_k=True` is a performance hint for one global decode
token, applied consistently on every rank. The kernel checks routing-dependent
eligibility. Leave it off for other workloads.

FP8 weights use the existing `transform_weights_for_mega_moe_sm90` and
`fp8_mega_moe` APIs with a fused buffer. The default buffer remains non-fused.
Fused buffers have a separate workspace contract, including split-K partial
storage, and cannot replace already allocated non-fused buffers.

## Weight layout and numerical contract

The transform returns a triple per layer: processed packed values, relative
scale bytes, and FP32 secondary scales. It accepts checkpoint UE8M0 as `uint8`,
`float8_e8m0fnu`, or FP32 positive powers of two. Optional FP32 per-expert
checkpoint secondary scales must be provided for both layers together.

For `layout='tiled'`, packed values have shape
`[E, N/256, K/128, 16384]`; each stage is a contiguous 16 KiB region.
L1 gate/up rows are interleaved in groups of eight. Scale tensors retain logical
`[E, N, K/32]` shapes, with a coalesced physical layout where applicable.
The transform also changes packed sign-bit organization and byte order.
Do not reshape a checkpoint directly into this layout or apply the transform
to an already processed tensor.

Relative exponents are bounded to an 11-exponent range. Smaller groups are
requantized to E2M1. Reference correctness therefore compares against the
**processed weights**, rather than the original unquantized checkpoint.
The device places its x64 compensation in the secondary scale where representable,
and uses the activation scale for experts whose secondary scale would overflow.

## Scheduling and tuning

Small expert tiles can decode packed values into registers and use swapAB
register/shared WGMMA. Larger workloads use split-M and specialized tail
handling. The math warpgroups execute the GEMMs, epilogues, and combine; there
is no separate epilogue/combine warp pool.

The CTA0 metadata path is narrowly enabled for the validated EP8 Flash geometry:
H4096/I2048, 256 experts, topk6, capacity4096, 78 selected SMs, local row counts
1/2/4/8 with a positive matching common bound, mode4 swapAB, and the matching
tile/SF/schedule settings. The specialization is selected automatically.
Other geometries retain the general metadata path. These thresholds are H20
measurements, not a claim of optimal tuning on every SM90 GPU.

## Two main optimizations

**Register decoding for small expert tiles.** Packed weights are transformed
into contiguous 16 KiB stages. Swapping WGMMA operands puts weight rows on its
fixed M dimension and valid token rows on its variable N dimension. The math
warpgroup decodes E2M1 directly into register A fragments, then issues RS WGMMA
against the shared-memory activations. Compared with expanding the weights into
shared memory, this removes the expanded-tile store/read and the associated
per-k-block proxy fence and warpgroup synchronization on this path.
Compile-time modes select N8/16/24/32/40/48 buckets and double buffering;
runtime valid-row counts select the actual bucket. Eligible swap accumulators
feed SwiGLU and activation quantization directly. Larger tiles retain a regular
fallback. Keeping modes separate also limits code-size and register-allocation
effects on the smallest loop.

**Split-M with specialized tails for larger workloads.** The MXFP4 path uses
128x256 tiles where the two math warpgroups cover disjoint 64-row activation
halves and share the decoded weight tile. This adapts the split-M structure of
the fused FP8 implementation to packed weights. Partial tiles select separate
compiled loops: no WGMMA for an empty half, RS swap buckets for up to 40 rows,
and a dual-warpgroup N96 swap path for 65--96 rows. Dynamic tail work is issued
in passes ordered by valid rows. These paths preserve the full tile's scaling
chain so changing token slot order does not change repeated output bits.
The default host heuristic selects split-M above 256 rows per rank when the
tiled/per-128 activation-scale configuration permits it. Forced inlining
prevents the tile callback from spilling its accumulators into outlined calls.

## Reproducing checks

Build and install the SGL wheel with `bash build_sgl_deep_gemm.sh` and
`python -m pip install dist/sgl_deep_gemm-*.whl`. A C++20-capable compiler is
required. Run the commands below from the repository root; GPU tests import
the installed wheel.

```bash
python sgl_deep_gemm/tests/test_sm90_mxfp4_weights.py
python sgl_deep_gemm/tests/test_sm90_fused_mxfp4.py --np 1 \
  --m 1 8 64 128 256 1024 2048 --fm 1 0 --bound --capacity 4096 --graph
python sgl_deep_gemm/tests/test_sm90_fused_mxfp4.py --np 8 \
  --m 1 2 4 8 64 256 --fm 1 0 --bound --split-k --capacity 4096 --graph
python sgl_deep_gemm/tests/bench_sm90_fused_mega_moe.py --impl pr440_mxfp4 --np 8 \
  --m 1 2 4 8 16 32 64 --global-m --bound --split-k --cap 4096 \
  --layout tiled --graph --iters 50 --pad-cycles 2000000 --num-sms 78
```

The correctness script reports `calc_diff`, deterministic replay, finite output,
and cumulative expert receive counts. Its tolerance is 0.002; this is not a
promise of bitwise agreement with PyTorch GEMMs. Default/off comparisons use
identical quantized inputs and require bitwise agreement.

Benchmark `--m` means rows per rank unless `--global-m` is supplied. The benchmark
uses a 256 MiB L2 flush and CUDA events after a synchronized device pad.
`median_us` is the median of per-iteration minimum times over ranks;
`max_rank_us` reports the corresponding maximum-rank statistic, which includes
start skew. Neither statistic is service latency or host wall time. Use separate
`DG_JIT_CACHE_DIR` values and three interleaved rounds for each variant.

The historical benchmark tables describe #473's H20-3e (SM90a) measurements.
They are not measurements of this SGL port or its subsequent optimizations.

Four-way Graph measurements against frozen #383/#411/#440 commits, including
M=1--8192 for Flash and Pro, are documented in
[the benchmark report](sm90-fused-mxfp4-benchmarks.md).
