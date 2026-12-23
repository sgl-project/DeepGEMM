"""Scheduling, storage-offset and CUDA graph lifetime regressions for SM90."""
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

import deep_gemm


def available():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def inputs(tokens, hidden=5120, experts=384):
    x = (torch.randn(tokens, hidden, device="cuda") / math.sqrt(hidden)).bfloat16()
    weight = torch.randn(experts, hidden, device="cuda", dtype=torch.bfloat16)
    return x, weight


def offset_copy(tensor, offset):
    storage = torch.empty(tensor.numel() + offset, device=tensor.device, dtype=tensor.dtype)
    view = storage[offset:].view_as(tensor)
    view.copy_(tensor)
    assert view.is_contiguous()
    return view


def check(x, weight, bias, ids, weights, mask=None):
    if mask is not None:
        assert (ids[~mask] == -1).all() and (weights[~mask] == 0).all()
        x, ids, weights = x[mask], ids[mask], weights[mask]
    scores = F.softplus(x.float() @ weight.float().T).sqrt()
    ranking = scores if bias is None else scores + bias
    torch.testing.assert_close(ranking.gather(1, ids), ranking.topk(ids.shape[1], dim=1).values,
                               atol=3e-6, rtol=2e-5)
    selected = scores.gather(1, ids)
    torch.testing.assert_close(weights, selected / (selected.sum(1, keepdim=True) + 1e-20),
                               atol=2e-6, rtol=2e-5)


def reject_unchanged(call, outputs, expression):
    before = [output.view(torch.uint8).clone() for output in outputs]
    try:
        call()
    except RuntimeError as error:
        assert expression in str(error), str(error)
    else:
        raise AssertionError("Expected an argument-validation failure")
    for output, expected in zip(outputs, before):
        assert torch.equal(output.view(torch.uint8), expected)


@torch.no_grad()
def test_sm90_gate_bounded_fallback():
    if not available():
        return
    original_sms = deep_gemm.get_num_sms()
    original_deterministic = deep_gemm.get_deterministic_algorithms()
    torch.manual_seed(810)
    torch.set_float32_matmul_precision("highest")
    try:
        deep_gemm.use_deterministic_algorithms(False)
        for tokens in (32, 65, 512, 8193):
            x, weight = inputs(tokens)
            bias = torch.randn(384, device="cuda") * 0.1
            for budget in (1, 2, 3, 6):
                if budget > original_sms:
                    continue
                deep_gemm.set_num_sms(budget)
                config = deep_gemm.get_bf16_mega_gate_config(tokens, 5120, 384, 6)
                assert not config["persistent"]
                assert 0 < config["num_ctas"] <= budget
                assert config["num_sms"] == config["num_ctas"]
                assert config["num_ctas"] % config["num_cluster_ctas"] == 0
                print("FALLBACK_CASE", tokens, budget, config["num_ctas"],
                      config["num_cluster_ctas"], flush=True)
                x.copy_(inputs(tokens)[0])
                mask = torch.arange(tokens, device="cuda") % 7 != 0
                x[~mask] = float("nan")
                out = (torch.empty((tokens, 6), device="cuda", dtype=torch.int64),
                       torch.empty((tokens, 6), device="cuda"))

                def gate():
                    return deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0,
                                                   bias=bias, mask=mask, out=out)

                gate()
                check(x, weight, bias, *out, mask)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gate()
                    gate()
                for replay in range(2):
                    x.copy_(inputs(tokens)[0])
                    mask.copy_(torch.arange(tokens, device="cuda") % 7 != replay)
                    x[~mask] = float("nan")
                    graph.replay()
                    check(x, weight, bias, *out, mask)
        # Verify actual launched grids, rather than trusting configuration metadata.
        deep_gemm.set_num_sms(min(original_sms, 6))
        cases = [inputs(tokens) for tokens in (32, 512, 8193)]
        for x, weight in cases:
            deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profile:
            for x, weight in cases:
                deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0)
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grids.json"
            profile.export_chrome_trace(str(path))
            events = json.loads(path.read_text())["traceEvents"]
        kernels = [e for e in events if e.get("cat") == "kernel" and
                   "sm90_bf16_mega_gate_impl" in e.get("name", "")]
        assert len(kernels) == len(cases)
        for event in kernels:
            assert math.prod(event["args"]["grid"]) <= deep_gemm.get_num_sms()
    finally:
        deep_gemm.set_num_sms(original_sms)
        deep_gemm.use_deterministic_algorithms(original_deterministic)


@torch.no_grad()
def test_sm90_gate_storage_offsets():
    if not available():
        return
    torch.manual_seed(811)
    for tokens in (32, 4096):
        x, weight = inputs(tokens)
        bias = torch.randn(384, device="cuda") * 0.1
        image = torch.zeros(tokens, device="cuda", dtype=torch.bool)
        out = (torch.full((tokens, 6), -11, device="cuda", dtype=torch.int64),
               torch.full((tokens, 6), -12.0, device="cuda"))
        for argument in ("x", "weight", "bias", "image_bias"):
            values = dict(x=x, weight=weight, bias=bias, image_bias=bias)
            values[argument] = offset_copy(values[argument], 1)
            assert values[argument].data_ptr() % 16 != 0

            def gate():
                return deep_gemm.bf16_mega_gate(
                    values["x"], values["weight"], 6, False, 0, 1.0, 0,
                    bias=values["bias"], image_bias=values["image_bias"],
                    image_token_mask=image, out=out)

            reject_unchanged(gate, out, "alignment")
        # Aligned offsets remain supported; scalar outputs/masks need no float4 alignment.
        scalar_out = (offset_copy(out[0], 1), offset_copy(out[1], 1))
        valid = offset_copy(torch.ones_like(image), 1)
        deep_gemm.bf16_mega_gate(offset_copy(x, 8), offset_copy(weight, 8), 6, False, 0, 1.0, 0,
                                 bias=offset_copy(bias, 4), mask=valid, out=scalar_out)
        check(x, weight, bias, *scalar_out)


@torch.no_grad()
def test_sm90_gate_pre_dispatch_validation():
    if not available():
        return
    torch.manual_seed(812)
    for tokens, hidden in ((0, 9216), (17, 9216), (32, 5120), (4096, 5120)):
        x, weight = inputs(tokens, hidden)
        capacity = max(128, tokens)
        ids = torch.full((capacity, 6), -13, device="cuda", dtype=torch.int64)
        weights = torch.full((capacity, 6), -14.0, device="cuda")
        qx = torch.zeros((capacity, hidden), device="cuda", dtype=torch.float8_e4m3fn)
        sf = torch.full((capacity, hidden // 128), -15.0, device="cuda")
        bad_qx = qx if hidden > 8192 else offset_copy(qx, 1)

        def gate():
            return deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0,
                                           out=(ids, weights), pre_dispatch_out=(bad_qx, sf))

        reject_unchanged(gate, (ids, weights, bad_qx, sf),
                         "kMaxHidden" if hidden > 8192 else "alignment")
        if tokens and hidden > 8192:
            # The new limit belongs to optional pre-dispatch, not the standalone gate.
            outputs = deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0)
            check(x, weight, None, *outputs)
    # The documented boundary succeeds, including aligned FP8/scalar-SF offset views.
    x, weight = inputs(17, 8192, 128)
    ids = torch.empty((128, 6), device="cuda", dtype=torch.int64)
    weights = torch.empty((128, 6), device="cuda")
    qx = offset_copy(torch.empty((128, 8192), device="cuda", dtype=torch.float8_e4m3fn), 16)
    sf = offset_copy(torch.empty((128, 64), device="cuda"), 1)
    deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0,
                             out=(ids, weights), pre_dispatch_out=(qx, sf))
    check(x, weight, None, ids[:17], weights[:17])
    assert (ids[17:] == -1).all() and (weights[17:] == 0).all()
    expected_x = torch.empty_like(qx)
    expected_sf = torch.empty_like(sf)
    expected_ids = torch.empty_like(ids)
    expected_weights = torch.empty_like(weights)
    route_ids, route_weights = deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0)
    deep_gemm.mega_moe_pre_dispatch_sm90(x, route_ids.to(torch.int32), route_weights,
        expected_x, expected_sf, expected_ids, expected_weights, 17, routed_scaling_factor=1.0)
    assert torch.equal(qx[:17].view(torch.uint8), expected_x[:17].view(torch.uint8))
    torch.testing.assert_close(sf[:17], expected_sf[:17], rtol=0, atol=0)
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


def graph_cases():
    result = []
    for tokens in (32, 4097):
        x, weight = inputs(tokens)
        out = (torch.empty((tokens, 6), device="cuda", dtype=torch.int64),
               torch.empty((tokens, 6), device="cuda"))
        result.append((x, weight, out))
    return result


def run_cases(cases):
    for x, weight, out in cases:
        deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0, out=out)


@torch.no_grad()
def test_sm90_gate_concurrent_mixed_graphs():
    if not available() or deep_gemm.get_num_sms() < 128:
        return
    torch.manual_seed(813)
    cases = [graph_cases(), graph_cases()]
    stream = torch.cuda.Stream()
    graphs = []
    for values in cases:
        run_cases(values)
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        # Both sizes in each graph force the capture's barrier allocation to grow.
        with torch.cuda.graph(graph, stream=stream):
            run_cases(values)
        graphs.append(graph)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    background = torch.cuda.Stream()
    matrix = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
    product = torch.empty_like(matrix)
    for repeat in range(12):
        for values in cases:
            for x, _, _ in values:
                x.copy_(inputs(x.shape[0])[0])
        background.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(background):
            for _ in range(4):
                torch.mm(matrix, matrix, out=product)
        for graph, replay_stream in zip(graphs, streams):
            replay_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(replay_stream):
                graph.replay()
        for replay_stream in streams:
            replay_stream.synchronize()
        for values in cases:
            for x, weight, out in values:
                check(x, weight, None, *out)
    background.synchronize()
    graphs[0].reset()
    gc.collect()
    run_cases(cases[0])  # Drain completed graph owners on a normal host call.
    graphs[1].replay()
    torch.cuda.synchronize()
    for x, weight, out in cases[1]:
        check(x, weight, None, *out)


@torch.no_grad()
def graph_exit_worker(mode):
    values = graph_cases()
    run_cases(values)
    retained = []
    for _ in range(12):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_cases(values)
        graph.replay()
        torch.cuda.synchronize()
        if mode == "keep":
            retained.append(graph)
        else:
            graph.reset()
            del graph
            gc.collect()
            run_cases(values)
    # Exercise CUDA user-object callbacks during interpreter teardown too.
    globals()["_exit_graphs"] = retained
    globals()["_exit_inputs"] = values


def test_sm90_gate_graph_process_exit():
    if not available() or deep_gemm.get_num_sms() < 128:
        return
    for mode in ("destroy", "keep", "keep"):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--graph-exit-worker", mode],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        assert result.returncode == 0, result.stdout


if __name__ == "__main__":
    if not available():
        print("SKIP: requires SM90", flush=True)
        raise SystemExit(0)
    torch.set_float32_matmul_precision("highest")
    if "--graph-exit-worker" in sys.argv:
        graph_exit_worker(sys.argv[-1])
    else:
        for test in (test_sm90_gate_bounded_fallback, test_sm90_gate_storage_offsets,
                     test_sm90_gate_pre_dispatch_validation, test_sm90_gate_concurrent_mixed_graphs,
                     test_sm90_gate_graph_process_exit):
            test()
            print(test.__name__, "PASSED", flush=True)
