
## Introduction

sgl-deep-gemm is a pypi package built from SGLang's customized branch of DeepGemm. Comparing with origina DeepGemm, it supports the following features to better support SGLang:
1. ABI support: ops are registered with `TORCH_LIBRARY` and the extension has no CPython dependency, so a single wheel runs on every Python version (it is still built against one PyTorch version).
2. pypi support: easy installation with `pip install sgl-deep-gemm`. No need to manually search for wheel links.
3. Fast iteration: add custom kernels and bump versions at no time.

## Usage
Build requirements include CUDA 12.9 or newer, a C++20 compiler with `std::format` support (for example GCC 13), and the elfutils development headers (`apt-get install libdw-dev` on Debian/Ubuntu). Initialize the CUTLASS and DeepJIT submodules with `git submodule update --init --recursive`.

To build it locally, run `bash build_sgl_deep_gemm.sh`, then pip install the wheel generated under `dist`.

K-grouped FP8 GEMM and its scale-packing helper preserve compact per-group scaling factors by default. Pass `use_padded_sf_layout=True` to both packing and GEMM when packed scales cover each group's padded K extent. The flag is appended to existing arguments, so existing positional calls retain their behavior.

SM100 Mega MoE sizes `BLOCK_M` from the expected tokens per expert, assuming every EP rank sends as many tokens as the local rank. Under attention data parallelism the ranks can be uneven, and an idle rank would then pick the smallest tile while it still computes the experts other ranks route to it. Pass `global_num_tokens` (the real token count summed over all EP ranks, identical on every rank) to `fp8_fp4_mega_moe`, `nvfp4_mega_moe`, or `bf16_mega_moe` to size tiles from the EP-wide load; pass the same value to `get_block_m_for_mega_moe` when laying out shared-expert scales. The hint only affects tile selection, and omitting it keeps the previous heuristic.

### Experimental paired Mega MoE tasks (SM103)

[Per-expert tiling, weight reuse and TMEM layout (中文)](megamoe-expert-tiles-zh.svg)

`DG_MEGA_MOE_EXPERT_TILES=1` enables experimental per-expert tiling on the routed NVFP4 path described below. Leave `DG_MEGA_MOE_TILES` unset. The scheduler repeatedly takes the largest of 256, 128 and 64 rows that fits the expert's remaining token count. A final 1–63 tokens occupy one masked 64-row page; empty experts use none. This mode does not require `DG_MEGA_MOE_PAIR_TASKS`.

**Optional weight packing.** For the SM103 expert path, pack both weight matrices once at model load. By default, start from the same row-shuffled NVFP4 `(data, scales)` tuples used with `weight_layout='trtllm'`. Use `DG_MEGA_MOE_EXPERT_TILES=1` on all ranks.

```python
l1_weights = deep_gemm.tile_trtllm_nvfp4(l1_trtllm)
l2_weights = deep_gemm.tile_trtllm_nvfp4(l2_trtllm)

deep_gemm.fp8_fp4_mega_moe(
    y=y, l1_weights=l1_weights, l2_weights=l2_weights, sym_buffer=buffer,
    weight_layout='trtllm_tile256', recipe=(1, 1, 16), activation='swiglu',
)
```

If starting with **canonical** quantized weights, skip the intermediate row-shuffled matrices. Call `deep_gemm.tile_trtllm_nvfp4(pair, source_layout='canonical')` for each input tuple instead. Use `[gate; up]` rows for GEMM1, plain down rows for GEMM2, and packed MN-major int32 scales `[E, N, K/64]` with row stride 1. These are the inputs to `transform_weights_for_mega_moe`, **not** its outputs. Canonical packing reorders both data and scales; the default TRT-LLM input path reuses the supplied scales. Both produce the same `trtllm_tile256` format.

For each `[E, N, K/2]` int8 matrix the helper returns contiguous `[E, N/256, K/256, 256, 128]` bytes and the matching scales. One K segment occupies 32 KiB: each CTA reads 128 adjacent rows of 128 bytes. The two GEMMs use `(N, K) = (10240, 7168)` and `(7168, 5120)`. The conversion allocates a new data tensor of the same byte size; do not repeat it per call. Keep the original weights if another kernel needs them. The explicit tiled format rejects unsupported configurations instead of falling back to a kernel that expects ordinary row-shuffled data. The ordinary `trtllm` path does not require packing.

Adjacent tiles of the same expert and N group share a weight load. Each full 512 rows form a 256 + 256 pair. If three tiles remain and the last two fit 64 rows each, they pair together so they can use the nine-stage ring. For example, 193 rows use a standalone 128 followed by a 64 + 1 pair; 321 use a standalone 256 followed by a 64 + 1 pair. Otherwise pairing starts at the first tile: 320 uses 256 + 64, and 448 uses 256 + 128 followed by a standalone 64.

The scheduler keeps the original expert order when no expert has more than two tiles. Otherwise it gives a bounded set of 1–16 token experts startup priority, then orders by descending tile count. If more than 14 local experts have at least 64 tokens each, they cannot all fit in one scheduling stripe. In that case experts with more than two claims still run in descending tile count, but those with one or two claims share a priority bucket. This interleaves short tasks instead of grouping all two-claim experts ahead of all singletons. It changes only the order, not tile sizes, pair membership or the number of tasks.

Each output slot records its bucket's ballot mask and its position within that mask. The warp resolves the source lane once after scanning the buckets, preserving expert ID order within each bucket.

All CTA pairs draw tasks for both GEMMs from a single device-wide counter. This path uses non-localized TRT-LLM weights, so the scheduler need not divide the N columns between locality domains. A claim identifies one tile or pair; each claim generates 40 GEMM1 tasks and 28 GEMM2 tasks, one per N column group. The first stripe visits 14 claims for one column at a time. Later full stripes visit two adjacent columns per claim. If an expert with at least three claims ends exactly one claim past the first stripe, the first two stripe widths become 15 and 13. The next boundary stays at 28. An incomplete stripe runs in claim order.

Each rank uses the same density decision for ordering and queue interleaving. A rank is dense if at least one local expert has three or more tiles and more than 14 local experts each have at least 64 tokens. Other ranks issue every GEMM1 task before the first GEMM2 task. This orders tickets without adding a grid barrier.

On a dense rank the queue starts with at least four fifths of GEMM1, alternates groups of 32 GEMM2 and 32 GEMM1 tasks, then finishes GEMM2. For `M` claims the scheduler reserves at least `12*M + 15*28 + 32` initial GEMM1 tasks, capped at `40*M`, and rounds the remaining GEMM1 tasks down to whole groups. For example, 54 claims give 1,744 initial GEMM1 tasks, 13 alternating groups of each kind, then 1,096 GEMM2 tasks.

This ordering guarantees issuance, not completion. For zero-based GEMM2 ticket `j`, the required stripe ends at claim `e <= min(M, floor(j/28) + 15)`, so `40*e <= 12*M + j + 15*28`. During interleaving, the 32-task margin covers the rest of the current GEMM2 group. The activation loader still waits for the corresponding GEMM1 data before reading it. The epilogue releases the scheduling slot when its first complete result is available, not during an intermediate accumulator exchange.

If a multi-claim expert starts in the last position of a stripe, the scheduler looks two, three and four positions ahead for the nearest expert with exactly one claim. It moves that claim into the last position and shifts the intervening claims forward by one. For example, a three-claim expert followed by a singleton at positions 13–16 produces the order 16, 13, 14, 15. Two consecutive two-claim experts followed by a singleton produce 17, 13, 14, 15, 16. If no singleton is in range, the order stays unchanged. This keeps requests for the same weight columns close together, but each claim still issues its own TMA loads.

The scheduling warp builds bit masks from expert prefix sums once. Lane `i` stores the rotation distance for boundary `14*i` and broadcasts it on demand. This covers boundaries 1–31; later boundaries keep their original order. The 15 + 13 first-stripe adjustment and a rotation at position 14 are mutually exclusive. Both GEMMs apply the same permutation, so the GEMM1 dependency limit still refers to the logical queue position. Neither dispatch order nor token pool offsets change.

The last arriving dispatch CTA publishes the counts for all experts. With more than 32 global experts, two warps share this work. One thread increments the CTA arrival counter and a 64-thread named barrier broadcasts the result. Publisher `p` handles experts `p`, `p + 64`, and so on. Each expert's count and its contribution to the rank sum are still sent by the same thread. The remaining dispatch warps can write source indices without joining this barrier.

Dispatch resolves the destination rank, token and top-k slot into a BF16 combine-row pointer once per routed token. It stores the aligned pointer table in the existing source-metadata workspace before publishing readiness. GEMM2 writeback reuses that pointer for every N tile. The pointers are local to this launch; neither the public buffer layout nor the cross-rank protocol changes.

The token pool uses 64-row pages. TMA and MMA heights round up to 16 rows. The internal activation scales are stored as `[page, K / 64, 128]` words. A small tile uses its starting page; a full 256 uses that page and the next for its two 128-row groups. This keeps the four K chunks of each TMA scale load contiguous (2 KiB) without changing the symmetric allocation or the input scale format. Weights use evict-first for one claim, normal priority for two or three, and evict-last for four or more. `get_block_m_for_mega_moe` still reports the host heuristic. Unsupported launches retain the regular configuration.

Each TMA warp and the MMA warp elect their issuing lane once before consuming tasks. The MMA warp specializes accumulator placement and scale copies for two row bounds: 128 for smaller tiles and 256 for full tiles. The instruction descriptor still carries the actual tile height rounded up to 16 rows. The two epilogue warpgroups split each tile into 32-, 64- or 128-row spans per group, skipping spans with no valid rows. GEMM1 reads four adjacent 8-row atoms at a time and GEMM2 reads two. Using 16-row BF16 output staging frees 8 KiB per CTA for the operand pipeline.

GEMM1 computes the two NVFP4 scales for adjacent rows together. Each lane takes its local nonnegative maximum and applies the same FP32 multiplication by `1/6` and saturating FP8 rounding as the final scale. This mapping is monotone, so the maximum of the rounded scales equals the rounded scale of the maximum. The rounded values are exactly representable in FP16: one `half2` shuffle and a pairwise maximum per step reduce both rows without rounding the activations or changing the FP32 reciprocal. Each warp stages two scale bytes per store. The writing warp gathers even or odd bytes from the four warps to restore the original row layout. When the activation scale is present, the lane holding a routing weight multiplies it by that scale once before broadcasting it.

| Largest tile in the claim | A/SFA slots | B/SFB slots | Operand storage per CTA |
| ---: | ---: | ---: | ---: |
| 256 | 5 | 6 | 208 KiB |
| 128 | 7 | 7 | 196 KiB |
| 64 or less | 9 | 9 | 216 KiB |

For a 256 + 1–64 pair, the smaller tile can use a sixth activation slot in the unused space before the weights. Only its first pass over a six-stage window uses this slot. Six advances return the cursor to its starting position, so the 256-row replay still uses just five activation slots. There is no second activation ring.

All three layouts share one allocation. On a layout change, each loader waits for its own slot's empty barrier at issue time. The activation loader also checks where the first tile's data and scales will land. The larger tile sets the slot stride, but only the rows loaded on the first pass determine how much of each slot is overwritten.

For example, switching from a 64-row layout to a 256-row layout increases the activation stride from 4 to 16 KiB per CTA. A full 256-row first pass waits for old slots 0–3 before issuing its first load, then waits for slots 4–7 while that load is in flight. For a 256 + 64 pair, the 64-row tile goes first. The first load only needs slot 0. The second checks its own slot 1 and waits for old slot 4 for data and old slot 2 for scales. Both loaders wait for the remaining old slots before issuing the third load.

The first two activation stages use at most 32 KiB at the low end, below every weight layout. The first two weights use the six slots common to all layouts, starting at the old cursor if both fit, or at the start of those six slots. This leaves the last three weights untouched. Each barrier retains its own phase. Within a layout, the activation cursor advances on every pass; only the weight cursor rewinds on replay. Dispatch counts share the output staging area until the dispatch/epilogue barrier.

Pairs whose trailing tile is at most 128 rows use disjoint TMEM accumulators. Each K window processes the trailing tile first and reuses B for the leading tile. The epilogue reads the trailing tile first as well, releasing its accumulator while the larger tile finishes. This changes execution order, not the greedy split or row offsets. For a 320-row expert the 64-row tail at offset 256 runs before the 256-row tile at offset 0.

Only two native 256-row tiles need to exchange partial sums. Their order reverses between windows so the last tile of one window continues into the next without another exchange. GEMM1 uses five windows of 6/6/6/6/4 stages (X/Y, Y/X, X/Y, Y/X, X/Y), GEMM2 four of 6/6/3/5 (Y/X, X/Y, Y/X, X/Y). Their FP32 accumulators use TMEM columns `[0, 256)` and `[176, 432)`. Each of two epilogue warpgroups saves 40 of the overlapping 80 columns in registers before the next tile overwrites them. Two K96 scale slots occupy `[432, 504)`. The MMA warp can load scales before waiting for accumulator ownership. No partial sum is rounded or recomputed.

The MMA warp addresses these 72 scale columns without carrying a cursor between windows. Each three-stage group issues four pairs of K96 MMAs using 36-column slots 0, 1, 0, 1. For the K64 tail the same space is divided into six 12-column slots. Each remaining stage uses slots 0, 1, 2, then 3 for an even stage index or 4 for an odd index. This starts outside the last K96 pair's slot and ends outside the next K96 pair's slot. It changes only the scale addresses, not the reduction order or the SMEM ring.

Each final window starts with at least one complete K96 group, so the K64 loop always accumulates into an existing result. One copy of that loop handles both GEMM1's single remaining stage and GEMM2's two stages. The GEMM2 epilogue also uses one loop body for up to eight 16-row stores per warpgroup. It still preloads the next destination pointers, waits for TMEM reads and stages BF16 data in shared memory before writing to the remote combine buffer.

TMEM loads and stores in the epilogue include the issuing warp's row address. Warp `w` within a warpgroup owns rows `32*w` through `32*w + 31`; the two 16-row loads start at `32*w` and `32*w + 16`. The allocator, MMA and scale copies still use the original allocation base.

In the final window both warpgroups read X from the overlapping end, alternating adjacent chunks. Two rounds of 32 columns per group in GEMM1 or three rounds of 16 in GEMM2 cover the entire overlap. After these reads finish, the groups restore Y and signal a separate handoff barrier across both CTAs. Y can finish its MMA while the groups read the rest of X. The full X slot is released only after its last read. Starting a new tile still requires waiting for its own slot's empty barrier, independently of the adjacent slot. This is an opt-in capacity experiment, not a general performance recommendation.

Set `DG_MEGA_MOE_PAIR_TASKS=1` on all ranks to try paired scheduling. It is off by default and does not change `BLOCK_M`. The specialization targets gated, routed-only NVFP4 with TRT-LLM weights, hidden size 7168, intermediate size 5120 and plain BF16 combine without broadcast or fused post-processing. It requires the SM103 K96 mainloop, SIMT pull, a full token pool with fewer than 65,536 M blocks, no L1 lead, at most 64 local experts, two epilogue warpgroups and standard store tiles. Other configurations use single-task scheduling.

Each cluster claims a pair of adjacent M tiles for the same expert and N group. If an expert has an odd number of M tiles, the last tile runs independently over the full K dimension. The scheduler counts logical rows (pairs or singletons), but token pool offsets and completion counters still refer to physical tiles. Paired outputs use independent accumulators and retain their original K reduction order.

When the longest expert spans at least three M tiles, dispatch and scheduling start with a bounded set of small experts (1–16 tokens). They take the first such experts in index order, up to `ceil(4 * clusters / GEMM1_N_clusters)` (eight at 146 SMs). This lets the first clusters start while dispatch fills larger tiles. The rest retain the descending M-tile count order.

The scheduler packs physical and logical row counts into the high and low halves of a 32-bit prefix sum. It interleaves two consecutive logical rows within each expert and locality domain so that adjacent claims can use the same weight columns. Before interleaving the two GEMMs, each domain schedules at least two thirds of its first-GEMM waves, subject to the existing dependency and small-workload rules.

The loaders and MMA warp use the same fixed sequence of K windows. Within each window, the first output releases each slot after its last read (MMAs 3, 6 and 8 in each three-stage K96 group). The activation loader replaces A and SFA in place. B and SFB stay resident; the weight loader waits for the same release and contributes a zero-byte arrival. The second output waits for the refill and consumes the same slots. Each physical slot tracks its own barrier phase because a pair visits it twice while a singleton visits it once. Only the last window can have a K64 tail.

The physical ring keeps all 9 stages at BM64 or 7 at BM128. Non-final windows contain whole K96 groups, so the number of stages in a window can be smaller than the ring. Each three-stage group uses all four TMEM scale slots in order. The K64 tail starts four base slots into the twelve-slot scale buffer and takes at most eight, leaving the beginning free for the next K96 group. The extra TMEM accumulator barriers add 32 or 16 bytes per CTA respectively. If the launch would exceed the SMEM limit, pairing stays off. [Slot lifetime diagram (中文)](megamoe-pairs-zh.svg)

The epilogue saves the claim locally and releases its scheduler slot when the first accumulator is ready. The second output still waits on its own accumulator. This releases only the task descriptor, not the SMEM operands or TMEM accumulators.

Run the host-side schedule checks from the repository root with `CUDA_HOME` set, then the bitwise comparisons on an SM103 GPU. Add `--oai-scales` to exercise SwiGLU-OAI with a clamp of 7, non-unit input and expert scales, and a separate pass with zero, tiny and large routing weights. Add `--bench 30` to `--check-pairs` to time `trtllm`, `trtllm-expert`, `trtllm-tiled` and, for supported fixed tiles, `trtllm-paired` with the same logical weights. Timings exclude packing.

```bash
c++ -std=c++20 -O2 -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" -Ithird-party/cutlass/include -Ideep_gemm/include \
    sgl_deep_gemm/tests/test_mega_moe_paired_tasks.cpp -o /tmp/check_mega_moe_pairs && /tmp/check_mega_moe_pairs
for tokens in 320 704 736 928 944 1024 1120 1152 3072; do
    python3 sgl_deep_gemm/tests/test_mega_moe_nvfp4_trtllm.py --check-pairs --num-experts 32 \
        --hidden 7168 --intermediate-hidden 5120 --num-global-experts 32 --num-topk 4 \
        --num-tokens "$tokens" --num-max-tokens-per-rank 7680
done
python3 sgl_deep_gemm/tests/test_mega_moe_nvfp4_trtllm.py --check-pairs --oai-scales \
    --num-experts 48 --num-global-experts 48 --num-topk 4 --num-tokens 3072
```

For an additional address check on SM103, use an NVCC toolchain that supports `-Xptxas=--g-tensor-memory-access-check`. Use a fresh JIT cache and do not benchmark the instrumented code. For example:

```bash
NVCC_APPEND_FLAGS=-Xptxas=--g-tensor-memory-access-check \
    compute-sanitizer --tool memcheck --target-processes all --error-exitcode 12 \
    python3 sgl_deep_gemm/tests/test_mega_moe_nvfp4_trtllm.py --check-pairs --oai-scales \
    --num-experts 32 --num-global-experts 32 --num-topk 4 --num-tokens 736
```

### Validation

Run wheel validation with `bash sgl_deep_gemm/run_tests.sh`. The Mega MoE reference comparisons require DeepEP with `ElasticBuffer`; Mega Gate and Mega mHC also require TileKernels and TileLang. Install the validation extras with `pip install 'sgl-deep-gemm[dev]'` (TileLang 0.1.9 and TileKernels 1.0.0). It runs legacy, lazy-init, and compute-sanitizer checks; `--skip-sanitizer` is available for ordinary development runs. Distributed MegaMoE runs include separate Hopper numerical accuracy coverage; the sanitizer's automatic discovery covers single-process tests and reports distributed entrypoints separately.

Run `bash sgl_deep_gemm/run_tests.sh --release` for reduced attention coverage and focused `memcheck`/`synccheck`, targeting a release gate under one hour. Selected cases retain their original assertions; other ordinary and distributed tests remain unchanged. The default command keeps the full suite; the table shows release / full attention case counts.

| GPU architecture | Dense MQA | Paged MQA | Sparse MQA |
| --- | ---: | ---: | ---: |
| Hopper (SM90) | 8 / 192 | 8 / 24 | unsupported |
| Blackwell (SM100/SM103) | 36 / 2304 | 72 / 4320 | 12 / 161 |
| Blackwell (SM120) | 16 / 256 | 16 / 48 | unsupported |

Use Compute Sanitizer 2025.4.1 or newer for Python tests; older releases can retain Python tensors while collecting host backtraces and exhaust GPU memory. Set `COMPUTE_SANITIZER` to select a separately installed executable. See [NVIDIA's release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html#updates-in-2025-4-1).

To release a new set of wheels, please contact SGLang team and run the [release workflow](https://github.com/sgl-project/sglang/actions/workflows/release-whl-deepgemm.yml) under SGLang repo

For each major version release (0.X.Y -> 0.(X+1).0), a new branch should be created (release/v0.(X+1).0) for stability purpose.

SM90 FP8/FP4 MegaMoE uses FP8 activations with FP8 or MXFP4 routed weights. SM90 has no native FP4 matrix multiplication; MXFP4 weights are software-decoded to FP8 operands for WGMMA.

Create the buffer with `get_symm_buffer_for_sm90_mega_moe(..., use_fp8_fp4=True)`, then call `fp8_mega_moe` for FP8 weights or `fp8_mxfp4_mega_moe` for MXFP4 weights. The default FP8 path and buffer remain unchanged. See the docstrings in [`mega/sm90_fp8_fp4.py`](../deep_gemm/mega/sm90_fp8_fp4.py) and [`mega/mxfp4.py`](../deep_gemm/mega/mxfp4.py) for weight preparation, buffer lifetime, and API contracts.

For any incoming pull requests, it should be rebased upon `dev` branch. Any newly added or modified tests should be put under `sgl_deep_gemm/tests`
