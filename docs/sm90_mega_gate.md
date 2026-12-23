# SM90 BF16 MegaGate

`bf16_mega_gate` supports Hopper BF16 router projection, scoring and Top-K.
Passing `pre_dispatch_out` also produces MegaMoE's FP8 activation and scale
buffers. The argument is optional; the standalone routing API remains available.

## Execution

- The general SM90 path supports masks, image bias, fixed/hash routes, expert
  remapping, shared experts and deterministic routing. It supports
  `sqrtsoftplus`, `sigmoid` and `identity` scoring.
- Eligible small H5120/E384 shapes use swapped operands, aligned Split-K and
  persistent producers. Router warpgroups are selected from the token tile and
  register budget rather than a fixed 32-token cutoff.
- Eligible prefill shapes use an M128/N96 tile with two math warpgroups, each
  computing M64/N96. Input loads, output writeback and routing share one kernel.
  Each worker publishes its score slices before its CTAs distribute Top-K rows.
- With pre-dispatch enabled, quantization uses either global X reads or the
  existing shared X stages. The shared path assigns physical K128 stage pairs
  to fixed quantization warpgroups. Quant consumers fence their reads before
  releasing a stage; math and quant consumers both participate in its empty
  barrier. Stage depth and register budgets account for both consumers.
- Shared quantization is admitted from K alignment, stage ownership, minimum
  work per quantization warpgroup and estimated working-set size relative to
  device L2 capacity. This is a reuse heuristic, not a cache-residency guarantee.
  Smaller working sets retain global quantization.
- Unsupported fast-path cases retain the general projection path. If needed,
  it runs pre-dispatch afterward; supplying `pre_dispatch_out` does not promise
  a single kernel for every configuration.

## Optional MegaMoE output

```python
ids, weights = deep_gemm.bf16_mega_gate(
    x, router_weight, top_k,
    use_shared_as_routed=False, num_shared_experts=0,
    routed_scaling_factor=1.5, ep_rank=0,
    scoring_func="sqrtsoftplus", bias=correction_bias,
    out=(route_ids, route_weights),
    pre_dispatch_out=(activation_fp8, activation_scales),
)
```

On SM90, X and router weights are contiguous BF16 tensors, hidden size is a
multiple of 256, and routed expert count is at most 512 and a multiple of four.
X, router weights, optional bias/image bias and FP8 activation output must have
16-byte-aligned data pointers; contiguity alone does not guarantee this for
offset views. Scalar masks and routing outputs do not need that vector alignment.
Top-K is at most 32. Optimized prefill currently requires H5120/E384 and K≤8;
other supported configurations use the general path.

For T active rows and capacity C≥T, `activation_fp8` is `[C,H]` E4M3,
`activation_scales` is `[C,H/128]` FP32, `route_ids` is `[C,K']` int64 and
`route_weights` is `[C,K']` FP32. K' includes any appended shared experts.
Supplying `pre_dispatch_out` requires H≤8192, including when the standalone
gate supports a larger hidden size. Invalid arguments are rejected before
writing caller-provided outputs.
Active activations use per-token, 128-element scales. Routing rows `[T,C)` are
initialized to IDs -1 and weights zero. Masked active rows produce the same
invalid routing output. Quantization and routing have separate validity rules:
all active activation rows are quantized, including masked routing rows.

Projection, ranking and output scaling retain the existing gate semantics:
bias affects expert selection; emitted weights use unbiased scores. FP32
reduction order may exchange nearly tied experts. Tests retain explicit
ranking/weight tolerances and report actual expert-set agreement.

Score-barrier storage is private to a recording stream within each CUDA graph
capture, with allocation lifetime attached to the graph. Independent graphs
can replay concurrently without sharing mutable barrier state. Runtime launch
metadata is available through `get_bf16_mega_gate_config(T,H,E,K)`.
Persistent SM90 launches are cooperative so peer producer CTAs can be resident
together. The general path bounds its grid to `set_num_sms()` and walks logical
tiles without waiting for producers that may still be queued. Graph destruction
only enqueues barrier owners; the next non-capturing gate call releases their
tensors on its host thread. No graph destructor creates detached threads.

## Validation and benchmarking

After building and installing the SGL wheel as described in
[`sgl_deep_gemm/README.md`](../sgl_deep_gemm/README.md):

```bash
CUDA_VISIBLE_DEVICES=0 python sgl_deep_gemm/tests/test_sm90_mega_gate.py
CUDA_VISIBLE_DEVICES=0 python sgl_deep_gemm/tests/test_sm90_mega_gate_pre_dispatch.py
CUDA_VISIBLE_DEVICES=0 python sgl_deep_gemm/tests/test_sm90_mega_gate_review.py
CUDA_VISIBLE_DEVICES=0 python sgl_deep_gemm/tests/test_mega_moe_pre_dispatch_sm90.py
CUDA_VISIBLE_DEVICES=0 python sgl_deep_gemm/tests/bench_sm90_megagate.py \
  --tokens 32 64 128 512 2048 4096 8192 --scope both --output timing.json
```

The benchmark also requires a compatible SGLang checkout and its kernel
dependencies. It records the imported source paths, revisions and hashes.
The reference runs SGLang's router and real SM90 pre-dispatch, with expert
GEMMs replaced by a staging boundary. The complete interval is gate start to
pre-dispatch completion, including FP8 quantization, scales and routing-tail
initialization. Masks are prepared before timing. This is an operator/staging
benchmark, not a full-model serving benchmark.

Formal timing uses warmed CUDA graphs with 32 calls per replay, 24 rounds,
rotating/reversing method order and five seconds of joint warmup. Reported
latencies are medians of replay averages. Input RNG depends on the requested
shape order; compare identical shape lists and verify the recorded input hashes.
Collect timelines in a separate `--profile-only` process. CUDA Event timing,
software timeline intervals and NCU durations are different measurements.
