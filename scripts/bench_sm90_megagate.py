"""Compare SGLang and SM90 MegaGate, optionally through MegaMoE pre-dispatch."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

import deep_gemm


# Keep the record format and event order in sync with sm90_bf16_mega_gate.cuh.
TRACE_SLOTS = 512
TRACE_PTR_ENV = "DG_SM90_MEGA_GATE_TRACE_PTR"
TRACE_CTA_ENV = "DG_SM90_MEGA_GATE_TRACE_CTA"
TRACE_SPANS = (
    ("Wait for empty stage", "k_block"),
    ("Issue TMA copies", "k_block"),
    ("Wait for full stage", "k_block"),
    ("Issue WGMMA group", "k_block"),
    ("WGMMA wait<1>", "k_block"),
    ("Drain WGMMA", None),
    ("Write scores to scratch", None),
    ("Publish scores and elect router", None),
    ("Route tokens", "first_token"),
)
ROUTE_WINNER_EVENT = 2 * len(TRACE_SPANS) + 1
def capture_graph(call, repetitions):
    """Use the same warmed-stream capture path for timing and CUPTI."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            call()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(repetitions):
            call()
    return graph


def time_graphs(calls, repetitions, rounds, warmup_seconds=5):
    graphs = {}
    for name, call in calls.items():
        graph = capture_graph(call, repetitions)
        graphs[name] = graph
        graph.replay()
    torch.cuda.synchronize()

    deadline = time.monotonic() + warmup_seconds
    while time.monotonic() < deadline:
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()

    samples = {name: [] for name in graphs}
    names = list(graphs)
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for round_idx in range(rounds):
        offset = round_idx % len(names)
        order = names[offset:] + names[:offset]
        if (round_idx // len(names)) % 2:
            order.reverse()
        for name in order:
            start.record()
            graphs[name].replay()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / repetitions)
    return {name: {"median_us": statistics.median(values), "samples_us": values}
            for name, values in samples.items()}


def capture_cupti_trace(run, directory, tokens, name):
    graph = capture_graph(run, 1)
    graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
        with torch.profiler.record_function(f"{name} MegaMoE input preparation"):
            graph.replay()
            torch.cuda.synchronize()

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-megamoe-input-{tokens}.json"
    profile.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    kernels = sorted((event for event in events if event.get("cat") == "kernel"), key=lambda event: event["ts"])
    if not kernels:
        raise RuntimeError(f"No GPU kernels in {path}; check CUPTI CUDA Graph activity support")
    origin = kernels[0]["ts"]
    summary = dict(path=str(path), gpu_span_us=max(event["ts"] + event["dur"] for event in kernels) - origin,
                   kernel_sum_us=sum(event["dur"] for event in kernels),
                   kernels=[dict(name=event["name"], start_us=event["ts"] - origin, duration_us=event["dur"])
                            for event in kernels])
    label = "SGLANG BASELINE PROFILE" if name == "sglang" else f"CUPTI PROFILE {name}"
    print(label, json.dumps(summary), flush=True)
    return summary


def capture_ncu(run):
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    try:
        run()
        torch.cuda.synchronize()
    finally:
        cudart.cudaProfilerStop()


def validate_staging(actual, reference, x, weight, bias, image_bias, image_mask, scale):
    tokens = x.shape[0]
    for output, expected in zip(actual[:2], reference[:2]):
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    for output, expected in zip(actual[2:], reference[2:]):
        torch.testing.assert_close(output[tokens:], expected[tokens:], rtol=0, atol=0)
    ids, weights = actual[2][:tokens], actual[3][:tokens]
    assert ((ids >= 0) & (ids < weight.shape[0])).all()
    assert (ids.diff(dim=1) > 0).all()
    same = (ids == reference[2][:tokens]).all(dim=1)
    torch.testing.assert_close(weights[same], reference[3][:tokens][same], rtol=3e-5, atol=3e-6)
    exact_rows = int(same.sum().item())
    metrics = dict(exact_expert_set_rows=exact_rows, near_tie_rows=tokens-exact_rows,
                   row_expert_set_agreement=exact_rows/tokens,
                   max_near_tie_rank_error=0.0, max_near_tie_weight_error=0.0)
    if exact_rows != tokens:
        # Different FP32 accumulation orders may exchange nearly tied experts.
        # Keep the API-test ranking and existing staging-weight tolerances.
        rows = (~same).nonzero().flatten()
        scores = torch.nn.functional.softplus(x[rows].double() @ weight.double().T).sqrt()
        ranking_bias = bias if image_bias is None else torch.where(image_mask[rows, None], image_bias, bias)
        ranking = scores + ranking_bias.double()
        topk = ids.shape[1]
        top_values = ranking.topk(topk, dim=1).values
        for selected_ids, selected_weights in ((ids[rows], weights[rows]),
                                              (reference[2][rows], reference[3][rows])):
            selected_ranks = ranking.gather(1, selected_ids).sort(dim=1, descending=True).values
            torch.testing.assert_close(selected_ranks, top_values, atol=3e-6, rtol=2e-5)
            selected_scores = scores.gather(1, selected_ids)
            expected_weights = selected_scores / selected_scores.sum(dim=1, keepdim=True) * scale
            torch.testing.assert_close(selected_weights.double(), expected_weights, atol=3e-6, rtol=3e-5)
            metrics["max_near_tie_rank_error"] = max(metrics["max_near_tie_rank_error"],
                                                     (selected_ranks-top_values).abs().max().item())
            metrics["max_near_tie_weight_error"] = max(metrics["max_near_tie_weight_error"],
                                                       (selected_weights-expected_weights).abs().max().item())
        metrics["near_tie_token_rows"] = rows.tolist()
    return metrics


@contextmanager
def sm90_megamoe_handoff(mega_moe, moe, x, input_ids, capacity, breakdown=False):
    tokens, hidden = x.shape
    topk = moe.config.num_experts_per_tok
    buf = SimpleNamespace(
        x=torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn, device=x.device),
        x_sf=torch.empty((capacity, hidden // 128), dtype=torch.float32, device=x.device),
        topk_idx=torch.empty((capacity, topk), dtype=torch.int64, device=x.device),
        topk_weights=torch.empty((capacity, topk), dtype=torch.float32, device=x.device),
    )
    route_rows = (buf.topk_idx[:tokens], buf.topk_weights[:tokens])
    # The measured interval begins at the gate, after preparing its mask input.
    image_mask = input_ids == moe.config.image_token_id

    def pre_dispatch(ids, weights, routed_scaling_factor):
        deep_gemm.mega_moe_pre_dispatch_sm90(
            x, ids, weights, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, tokens,
            routed_scaling_factor=routed_scaling_factor,
        )

    def stage_baseline(_experts, _hidden_states, ids, weights, *, routed_scaling_factor, **kwargs):
        assert not kwargs.get("routing_in_buffer", False)
        pre_dispatch(ids.to(torch.int32).contiguous(), weights.contiguous(), routed_scaling_factor)

    def baseline():
        mega_moe._run_mega_routed(moe, x, None, input_ids, tokens)

    supports_pre_dispatch = "pre_dispatch_out" in inspect.signature(deep_gemm.bf16_mega_gate).parameters

    def run_gate(mask, stage_input=False):
        outputs = (buf.topk_idx, buf.topk_weights) if stage_input else route_rows
        kwargs = {"pre_dispatch_out": (buf.x, buf.x_sf)} if stage_input else {}
        deep_gemm.bf16_mega_gate(
            x, moe.gate.weight, topk, False, 0, moe.routed_scaling_factor, 0, "sqrtsoftplus",
            bias=moe.gate.e_score_correction_bias, image_bias=moe.gate.e_score_correction_bias_vl,
            image_token_mask=mask if moe.gate.e_score_correction_bias_vl is not None else None,
            out=outputs, **kwargs,
        )

    def mega_gate():
        run_gate(image_mask)

    def mega():
        run_gate(image_mask, stage_input=supports_pre_dispatch)
        if not supports_pre_dispatch:
            pre_dispatch(*route_rows, 1.0)

    runs = dict(sglang=baseline, mega=mega)

    def snapshot():
        ids, order = buf.topk_idx.sort(dim=1)
        return (buf.x[:tokens].view(torch.uint8).clone(), buf.x_sf[:tokens].clone(),
                ids, buf.topk_weights.gather(1, order))

    with ExitStack() as stack:
        gate_flag = getattr(mega_moe.envs, "SGLANG_OPT_DEEPGEMM_MEGA_GATE", None)
        if gate_flag is not None:
            stack.enter_context(gate_flag.override(False))
        # Keep SGLang's routing dispatcher and stop at the real SM90 pre-dispatch.
        stack.enter_context(patch.object(mega_moe, "run_mega_routed_experts", stage_baseline))
        if hasattr(mega_moe, "_mega_moe_buffer"):
            stack.enter_context(patch.object(mega_moe, "_mega_moe_buffer", lambda _moe: buf))
        expected = None
        validation = {}
        for name, run in runs.items():
            buf.x[:tokens].view(torch.uint8).fill_(255)
            buf.x_sf[:tokens].fill_(-1)
            buf.topk_idx.fill_(-2)
            buf.topk_weights.fill_(-1)
            run()
            assert (buf.topk_idx[tokens:] == -1).all() and (buf.topk_weights[tokens:] == 0).all()
            actual = snapshot()
            if expected is None:
                assert (actual[2][:tokens] >= 0).all() and (actual[1] > 0).all()
                expected = actual
                continue
            validation[name] = validate_staging(actual, expected, x, moe.gate.weight,
                                              moe.gate.e_score_correction_bias, moe.gate.e_score_correction_bias_vl,
                                              image_mask, moe.routed_scaling_factor)
        mega_gate()
        validation["mega_gate"] = validate_staging(snapshot(), expected, x, moe.gate.weight,
                                                  moe.gate.e_score_correction_bias, moe.gate.e_score_correction_bias_vl,
                                                  image_mask, moe.routed_scaling_factor)
        if breakdown:
            def gate_with_mask_creation():
                run_gate(input_ids == moe.config.image_token_id)

            runs.update(mega_gate_with_mask=gate_with_mask_creation, mega_gate_precomputed_mask=mega_gate,
                        mega_pre_dispatch=lambda: pre_dispatch(*route_rows, 1.0))
        yield runs, mega_gate, route_rows, validation


def format_kernel_trace(host, ctas, tokens, config):
    events, intervals, route_winners = [], [], []
    producers = config["num_expert_groups"] * config["num_split_k"]
    threads = config.get("num_threads", config["num_gate_warpgroups"] * 128)
    warps = threads // 32
    roles = ["TMA", "WGMMA", "CTA publish"] + [f"Route warp {warp}" for warp in range(warps)]
    publish_label = "Logical worker synchronized" if config.get("global_persistent", False) else (
        "Route partition ready" if config.get("num_cluster_ctas", 1) > 1 else "Router elected")
    attempted = dropped = unpaired = 0
    origin = None
    for row, cta in enumerate(ctas):
        token_tile, producer = divmod(cta, producers)
        split, expert_group = divmod(producer, config["num_expert_groups"])
        events.append(dict(name="process_name", ph="M", pid=cta, tid=0,
                           args=dict(name=f"CTA {cta} (tile {token_tile}, expert group {expert_group}, split {split})")))
        for track, role in enumerate(roles):
            count = host[row, track, 0, 0].item()
            if count == 0:
                continue
            attempted += count
            dropped += max(0, count - TRACE_SLOTS)
            events.append(dict(name="thread_name", ph="M", pid=cta, tid=track, args=dict(name=role)))
            begin = None
            for value, timestamp in host[row, track, 1:1 + min(count, TRACE_SLOTS)].tolist():
                event, aux = value >> 56, value & ((1 << 56) - 1)
                origin = timestamp if origin is None else min(origin, timestamp)
                if event == ROUTE_WINNER_EVENT:
                    winner = dict(cta=cta, token_tile=token_tile)
                    route_winners.append(winner)
                    intervals.append(dict(name=publish_label, cat=role, ph="i", s="t",
                                          pid=cta, tid=track, ts=timestamp, args=winner))
                elif 1 <= event < ROUTE_WINNER_EVENT and event % 2:
                    if begin is not None:
                        raise RuntimeError(f"Overlapping MegaGate trace markers on CTA {cta}, {role}")
                    begin = event, timestamp, aux
                elif begin is not None and event == begin[0] + 1 and aux == begin[2]:
                    label, detail = TRACE_SPANS[(event - 2) // 2]
                    begin_ns = begin[1]
                    intervals.append(dict(name=label, cat=role, ph="X", pid=cta, tid=track,
                                          ts=begin_ns, dur=(timestamp - begin_ns) / 1000,
                                          args={detail: aux} if detail else {}))
                    begin = None
                else:
                    raise RuntimeError(f"Unexpected MegaGate trace marker {event} on CTA {cta}, {role}")
            unpaired += begin is not None
    if origin is None:
        raise RuntimeError("MegaGate trace is empty. Build DeepGEMM with the trace-enabled launcher and kernel.")
    for interval in intervals:
        interval["ts"] = (interval["ts"] - origin) / 1000
    metadata = dict(trace_schema=1, tokens=tokens,
                    grid=config.get("num_ctas", math.ceil(tokens / config["block_tokens"]) * producers),
                    threads=threads, captured_ctas=len(ctas), slots_per_track=TRACE_SLOTS,
                    captured_first_tile_only=bool(config.get("persistent", False)),
                    attempted_events=attempted, dropped_events=dropped, unpaired_intervals=unpaired,
                    route_winners=route_winners, config=config)
    return dict(traceEvents=events + intervals, displayTimeUnit="us", metadata=metadata)


def capture_kernel_trace(run, out, args, tokens, config):
    if config.get("prefill_handoff", False):
        if args.kernel_profile_cta is not None:
            raise ValueError("Use NCU to inspect individual prefill CTAs")
        # The prefill pipeline has different math and routing tracks from the
        # legacy projection. Record actual launches without applying its schema.
        summary = capture_cupti_trace(run, args.kernel_profile_dir, tokens, "mega-prefill")
        summary["trace_kind"] = "CUPTI dual-warpgroup projection with fused routing/quantization"
        return summary
    producers = config["num_expert_groups"] * config["num_split_k"]
    grid = config.get("num_ctas", math.ceil(tokens / config["block_tokens"]) * producers)
    cta = args.kernel_profile_cta
    ctas = range(grid) if cta is None else [cta]
    tracks = 3 + config.get("num_threads", config["num_gate_warpgroups"] * 128) // 32
    trace = torch.zeros((len(ctas), tracks, TRACE_SLOTS + 1, 2), dtype=torch.int64, device="cuda")
    run()  # Refresh the MegaGate output after timing paths that share the routing buffer.
    expected = tuple(tensor.clone() for tensor in out)
    trace_env = {TRACE_PTR_ENV: str(trace.data_ptr()), TRACE_CTA_ENV: str(-1 if cta is None else cta)}
    previous = {name: os.environ.get(name) for name in trace_env}
    os.environ.update(trace_env)
    try:
        run()  # Warm the instrumented JIT specialization.
        trace.zero_()
        run()
        torch.cuda.synchronize()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    for actual, reference in zip(out, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    profile = format_kernel_trace(trace.cpu(), ctas, tokens, config)
    profile["metadata"].update(hidden=args.hidden, experts=args.experts, topk=args.topk)
    args.kernel_profile_dir.mkdir(parents=True, exist_ok=True)
    path = args.kernel_profile_dir / f"sm90-megagate-{tokens}.json"
    path.write_text(json.dumps(profile))
    summary = {key: value for key, value in profile["metadata"].items() if key != "route_winners"}
    summary.update(path=str(path), routing_ctas=len(profile["metadata"]["route_winners"]))
    print("PROFILE", json.dumps(summary), flush=True)
    return summary


def revision(path):
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def tensor_sha256(tensor):
    if tensor is None:
        return None
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[32, 64, 128, 2048, 4096, 8192],
                        help="Local input rows passed to MoEGate, including any graph padding in the target shape")
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--route-mode", choices=("vision", "text"), default="vision",
                        help="Use the target vision router or the draft text-only router")
    parser.add_argument("--repetitions", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--warmup-seconds", type=float, default=5,
                        help="Warm all captured paths together before formal timing")
    parser.add_argument("--scope", choices=("full", "gate", "both"), default="full",
                        help="Time through pre-dispatch, gate-only, or both in the same process")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--handoff-capacity", type=int,
                        help="MegaMoE per-rank buffer rows (default: at least 8192, aligned to 128)")
    parser.add_argument("--timing-breakdown", action="store_true",
                        help="Also time gate with/without mask creation and pre-dispatch separately")
    parser.add_argument("--per-shape-capacity", action="store_true",
                        help="Use at least 8192 buffer rows per shape instead of one capacity for the whole sweep")
    parser.add_argument("--ncu", choices=("sglang", "mega"),
                        help="Profile one warmed eager call per shape with Nsight Compute")
    parser.add_argument("--profile-only", action="store_true",
                        help="Collect timelines without reporting latency from the profiler process")
    parser.add_argument("--kernel-profile-dir", type=Path,
                        help="Write the MegaGate timeline (globaltimer for custom projection, CUPTI for standalone GEMM)")
    parser.add_argument("--kernel-profile-cta", type=int, help="Record only this CTA index for each shape")
    parser.add_argument("--baseline-profile-dir", type=Path, help="Write CUPTI traces of both staging paths per shape")
    args = parser.parse_args()
    if min(*args.tokens, args.repetitions, args.rounds) <= 0:
        parser.error("tokens, repetitions and rounds must be positive")
    if not math.isfinite(args.warmup_seconds) or args.warmup_seconds < 0:
        parser.error("--warmup-seconds must be finite and nonnegative")
    if args.timing_breakdown and args.scope != "full":
        parser.error("--timing-breakdown requires --scope full")
    if args.per_shape_capacity and args.handoff_capacity is not None:
        parser.error("--per-shape-capacity and --handoff-capacity are mutually exclusive")
    if args.ncu:
        if args.profile_only or args.kernel_profile_dir or args.baseline_profile_dir:
            parser.error("--ncu requires a separate run from timeline collection")
    elif args.output is None:
        parser.error("--output is required for benchmark timing")
    if bool(args.kernel_profile_dir or args.baseline_profile_dir) != args.profile_only:
        parser.error("Timeline directories require --profile-only; run formal timing in a separate process")
    if args.kernel_profile_cta is not None and args.kernel_profile_dir is None:
        parser.error("--kernel-profile-cta requires --kernel-profile-dir")
    capacity = args.handoff_capacity
    if capacity is None:
        capacity = math.ceil(max(8192, *args.tokens) / 128) * 128
    if capacity < max(args.tokens) or capacity % 128 != 0:
        parser.error("--handoff-capacity must cover the largest shape and be a multiple of 128")
    if os.environ.get(TRACE_PTR_ENV) not in (None, "", "0"):
        parser.error(f"Unset {TRACE_PTR_ENV} before running the benchmark")
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.manual_seed(20261124)

    from sglang.srt.eplb.expert_location import ExpertLocationMetadata, set_global_expert_location_metadata
    from sglang.srt.layers.moe import mega_moe
    from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
    from sglang.srt.models.deepseek_v2 import MoEGate
    from sglang.srt.runtime_context import get_exec, get_parallel, publish
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path="dummy", device="cuda", moe_a2a_backend="megamoe"), role="test")
    from sglang.srt.layers.moe.utils import initialize_moe_config
    initialize_moe_config()
    get_parallel().override_permanently(attn_cp_size=1, moe_ep_size=1, moe_ep_rank=0, tp_group=SimpleNamespace(world_size=1))
    # Older SGLang dispatchers require placement metadata even for the single-rank identity layout.
    expert_ids_cpu = torch.arange(args.experts, dtype=torch.int64)[None, :]
    expert_ids = expert_ids_cpu.to(device="cuda")
    # SGLang reserves one slot per physical expert and pads unused replicas with -1.
    logical_to_physical_cpu = expert_ids_cpu.new_full((1, args.experts, args.experts), -1)
    logical_to_physical_cpu[..., 0] = expert_ids_cpu
    set_global_expert_location_metadata(ExpertLocationMetadata(
        physical_to_logical_map=expert_ids,
        physical_to_logical_map_cpu=expert_ids_cpu,
        logical_to_all_physical_map=logical_to_physical_cpu.to(device="cuda"),
        logical_to_all_physical_map_cpu=logical_to_physical_cpu,
        logical_to_all_physical_map_num_valid=torch.ones_like(expert_ids),
        ep_size=1,
        logical_to_rank_dispatch_physical_map=expert_ids,
    ))
    config = SimpleNamespace(hidden_size=args.hidden, n_routed_experts=args.experts, topk_method="noaux_tc",
                             model_type="deepseek_v41", num_experts_per_tok=args.topk,
                             moe_intermediate_size=2304, image_token_id=66)
    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            gate = MoEGate(config, quant_config=None, is_deepseek_v4=True,
                           vl_correction_bias=args.route_mode == "vision")
    finally:
        torch.set_default_dtype(original_dtype)
    gate.weight.normal_()
    bias = gate.e_score_correction_bias
    bias.normal_(std=0.1)
    if gate.e_score_correction_bias_vl is not None:
        gate.e_score_correction_bias_vl.normal_(std=0.12)
    scale = 1.5
    topk = TopK(args.topk, layer_id=0, scoring_func="sqrtsoftplus", renormalize=True,
                correction_bias=bias, sqrtsoftplus_log1p=True, output_format=TopKOutputFormat.STANDARD,
                routed_scaling_factor=scale, allow_routed_experts_capture=False)
    experts = SimpleNamespace(should_fuse_routed_scaling_factor_in_topk=False,
                              moe_runner_config=SimpleNamespace(swiglu_limit=None))
    moe = SimpleNamespace(config=config, is_hash=False, gate=gate, topk=topk, experts=experts,
                          layer_id=0, num_fused_shared_experts=0, routed_scaling_factor=scale,
                          routed_scaling_factor_fused_in_topk=False,
                          mega_shared_l1_weights=None, mega_shared_l2_weights=None)

    sources = [Path(inspect.getfile(obj)).resolve() for obj in (MoEGate, TopK, mega_moe, mega_moe.vision_topk)]
    result = dict(metadata=dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                               deep_gemm=deep_gemm.__file__, revision=revision(Path(__file__).resolve().parent),
                               sglang_revision=revision(sources[0].parent),
                               sglang_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                               hidden=args.hidden, experts=args.experts, topk=args.topk, seed=20261124,
                               sglang_baseline=f"single-rank _run_mega_routed fallback + {args.route_mode} router + SM90 pre-dispatch",
                               route_mode=args.route_mode,
                               handoff="megamoe-sm90", handoff_capacity=None if args.per_shape_capacity else capacity,
                               routed_scaling_factor=scale,
                               sglang_router_logits_dtype="float32",
                               sglang_uses_padding_bound=False, sglang_uses_expert_remap=False,
                               tiny_gemm_max_tokens=gate.tiny_router_gemm_max_tokens,
                               repetitions=args.repetitions, rounds=args.rounds,
                               warmup_seconds=args.warmup_seconds, scope_mode=args.scope,
                               pdl=deep_gemm.get_pdl()), cases=[])
    result["metadata"].update(
        measurement="CUDA Event around graph replay, divided by captured calls; median of replay averages",
        scope="gate start through pre-dispatch completion: routing plus FP8 quantization/SF and routing-tail initialization",
        mask_preparation="outside timing; prepared image_token_mask input for MegaGate",
        token_order=args.tokens, fixture_rng="one seed for the run; activations depend on preceding shapes",
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        jit_cache_dir=os.environ.get("DG_JIT_CACHE_DIR"),
        per_shape_capacity=args.per_shape_capacity,
        deterministic_algorithms=deep_gemm.get_deterministic_algorithms(),
        mode="ncu" if args.ncu else "timeline" if args.profile_only else "timing",
        validation="exact FP8/SF/padding; SGLang weights; FP64 near-tie oracle with existing API tolerances",
        ranking_tolerance=dict(atol=3e-6, rtol=2e-5), weight_tolerance=dict(atol=3e-6, rtol=3e-5),
        weight_sha256=tensor_sha256(gate.weight), bias_sha256=tensor_sha256(bias),
        image_bias_sha256=tensor_sha256(gate.e_score_correction_bias_vl),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        loaded_package_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (Path(deep_gemm.__file__).parent / "_C.so",
                                            *(Path(deep_gemm.__file__).parent / "include/deep_gemm" / name
                                              for name in ("impls/sm90_bf16_mega_gate.cuh",
                                                           "impls/sm90_bf16_mega_gate_prefill.cuh",
                                                           "impls/sm90_mega_gate_prefill_scoring.cuh",
                                                           "epilogue/mega_gate.cuh",
                                                           "layout/mega_gate.cuh")))
                               if path.is_file()},
    )
    result["metadata"]["per_series_scope"] = {
        "sglang": "gate-only" if args.scope == "gate" else "gate through pre-dispatch",
        "mega": "gate-only" if args.scope == "gate" else "gate through pre-dispatch",
    }
    if args.scope == "both":
        result["metadata"]["per_series_scope"].update(sglang_gate="gate-only", mega_gate="gate-only")
    if args.scope == "gate":
        result["metadata"]["scope"] = "gate GEMM through scoring/Top-K; no quantization, SF or padding"
    print(json.dumps(result["metadata"]), flush=True)
    for tokens in args.tokens:
        case_capacity = math.ceil(max(8192, tokens) / 128) * 128 if args.per_shape_capacity else capacity
        launch = deep_gemm.get_bf16_mega_gate_config(tokens, args.hidden, args.experts, args.topk)
        gate_launch = launch
        if launch.get("prefill_single_kernel", False) and args.scope != "gate":
            launch = dict(launch, num_threads=launch["fused_num_threads"],
                          num_router_warps=launch["fused_num_router_warps"], num_stages=launch["fused_num_stages"])
        if args.kernel_profile_cta is not None:
            grid = launch.get("num_ctas", math.ceil(tokens / launch["block_tokens"]) *
                              launch["num_expert_groups"] * launch["num_split_k"])
            if not 0 <= args.kernel_profile_cta < grid:
                parser.error(f"--kernel-profile-cta outside grid [0, {grid}) for {tokens} tokens")
        x = (torch.randn(tokens, args.hidden, device="cuda") / math.sqrt(args.hidden)).bfloat16()
        input_ids = torch.full((tokens,), 3, device="cuda", dtype=torch.int64)
        if args.route_mode == "vision":
            input_ids[1::2] = config.image_token_id
        with (
            get_exec().moe.override(ep_dispatch_algorithm=None),
            sm90_megamoe_handoff(mega_moe, moe, x, input_ids, case_capacity,
                                args.timing_breakdown) as (runs, mega_gate, out, validation),
        ):
            sglang_full = runs["sglang"]

            def sglang_gate():
                with patch.object(mega_moe, "run_mega_routed_experts", lambda *a, **kw: None):
                    sglang_full()

            if args.scope == "gate":
                runs = dict(sglang=sglang_gate, mega=mega_gate)
            elif args.scope == "both":
                runs = dict(runs, mega_gate=mega_gate, sglang_gate=sglang_gate)
            entry = dict(tokens=tokens, image_tokens=tokens // 2 if args.route_mode == "vision" else 0,
                         validation=validation, config=launch,
                         row_expert_set_agreement=validation["mega"]["row_expert_set_agreement"],
                         handoff_capacity=case_capacity,
                         x_sha256=tensor_sha256(x), input_ids_sha256=tensor_sha256(input_ids))
            if args.scope == "both":
                entry["gate_config"] = gate_launch
            result["cases"].append(entry)
            if args.ncu:
                print("NCU_CAPTURE", json.dumps(entry), flush=True)
                capture_ncu(runs[args.ncu])
                if args.output:
                    args.output.write_text(json.dumps(result, indent=2) + "\n")
                continue

            if not args.profile_only:
                timing = time_graphs(runs, args.repetitions, args.rounds, args.warmup_seconds)
                entry.update(timing=timing, speedup=timing["sglang"]["median_us"] / timing["mega"]["median_us"])
                label = "gate" if args.scope == "gate" else "gate through pre-dispatch"
                print(f"{tokens:5d}  SGLang {label} {timing['sglang']['median_us']:8.3f} us  "
                      f"MegaGate {label} {timing['mega']['median_us']:8.3f} us  {entry['speedup']:.3f}x",
                      flush=True)
                if args.scope == "both":
                    entry["gate_speedup"] = timing["sglang_gate"]["median_us"] / timing["mega_gate"]["median_us"]
                    print(f"{tokens:5d}  SGLang gate {timing['sglang_gate']['median_us']:8.3f} us  "
                          f"MegaGate gate {timing['mega_gate']['median_us']:8.3f} us  {entry['gate_speedup']:.3f}x",
                          flush=True)
            if args.kernel_profile_dir is not None:
                entry["kernel_profile"] = capture_kernel_trace(runs["mega"], out, args, tokens, launch)
            if args.baseline_profile_dir is not None:
                entry["baseline_profile"] = capture_cupti_trace(runs["sglang"], args.baseline_profile_dir, tokens, "sglang")
                entry["mega_profile"] = capture_cupti_trace(runs["mega"], args.baseline_profile_dir, tokens, "mega")
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
