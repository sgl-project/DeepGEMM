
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

Set `DG_MEGA_MOE_PAIR_TASKS=1` on all ranks to try paired scheduling. It is off by default and does not change `BLOCK_M`. The specialization targets gated, routed-only NVFP4 with TRT-LLM weights, hidden size 7168, intermediate size 5120 and plain BF16 combine without broadcast or fused post-processing. It requires the SM103 K96 mainloop, SIMT pull, a full token pool with fewer than 65,536 M blocks, no L1 lead, at most 64 local experts, two epilogue warpgroups and standard store tiles. Other configurations use single-task scheduling.

Each cluster claims a pair of adjacent M tiles for the same expert and N group. If an expert has an odd number of M tiles, the last tile runs independently over the full K dimension. The scheduler counts logical rows (pairs or singletons), but token pool offsets and completion counters still refer to physical tiles. Paired outputs use independent accumulators and retain their original K reduction order.

When the longest expert spans at least three M tiles, dispatch and scheduling start with a bounded set of small experts (1–16 tokens). They take the first such experts in index order, up to `ceil(4 * clusters / GEMM1_N_clusters)` (eight at 146 SMs). This lets the first clusters start while dispatch fills larger tiles. The rest retain the descending M-tile count order.

The scheduler packs physical and logical row counts into the high and low halves of a 32-bit prefix sum. It interleaves two consecutive logical rows within each expert and locality domain so that adjacent claims can use the same weight columns. Before interleaving the two GEMMs, each domain schedules at least two thirds of its first-GEMM waves, subject to the existing dependency and small-workload rules.

The loaders and MMA warp use the same fixed sequence of K windows. Within each window, the first output releases each slot after its last read (MMAs 3, 6 and 8 in each three-stage K96 group). The activation loader replaces A and SFA in place. B and SFB stay resident; the weight loader waits for the same release and contributes a zero-byte arrival. The second output waits for the refill and consumes the same slots. Each physical slot tracks its own barrier phase because a pair visits it twice while a singleton visits it once. Only the last window can have a K64 tail.

The physical ring keeps all 9 stages at BM64 or 7 at BM128. Non-final windows contain whole K96 groups, so the number of stages in a window can be smaller than the ring. Each three-stage group uses all four TMEM scale slots in order. The K64 tail starts four base slots into the twelve-slot scale buffer and takes at most eight, leaving the beginning free for the next K96 group. The extra TMEM accumulator barriers add 32 or 16 bytes per CTA respectively. If the launch would exceed the SMEM limit, pairing stays off. [Slot lifetime diagram (中文)](megamoe-pairs-zh.svg)

The epilogue saves the claim locally and releases its scheduler slot when the first accumulator is ready. The second output still waits on its own accumulator. This releases only the task descriptor, not the SMEM operands or TMEM accumulators.

Run the host-side schedule checks from the repository root with `CUDA_HOME` set, then the bitwise comparisons on an SM103 GPU. Add `--bench 30` to `--check-pairs` to time both `trtllm` and `trtllm-paired` with the same weights.

```bash
c++ -std=c++20 -O2 -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" -Ithird-party/cutlass/include -Ideep_gemm/include \
    sgl_deep_gemm/tests/test_mega_moe_paired_tasks.cpp -o /tmp/check_mega_moe_pairs && /tmp/check_mega_moe_pairs
for tokens in 320 704; do
    python3 sgl_deep_gemm/tests/test_mega_moe_nvfp4_trtllm.py --check-pairs --num-experts 32 \
        --hidden 7168 --intermediate-hidden 5120 --num-global-experts 32 --num-topk 4 \
        --num-tokens "$tokens" --num-max-tokens-per-rank 7680
done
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
