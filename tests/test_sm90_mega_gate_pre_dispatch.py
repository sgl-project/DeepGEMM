"""Quantization stays bitwise exact; alternate GEMMs retain the routing contract."""
import math
from types import SimpleNamespace

import torch
import deep_gemm


def available():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def fixture(tokens, shared=False, topk=6, *, hidden=5120, experts=384):
    capacity = math.ceil(max(1, tokens) / 128) * 128 + 128
    x = (torch.randn(tokens, hidden, device="cuda") / math.sqrt(hidden)).bfloat16()
    w = torch.randn(experts, hidden, device="cuda", dtype=torch.bfloat16)
    mask = torch.arange(tokens, device="cuda") % 7 != 0
    image = torch.arange(tokens, device="cuda") % 2 == 0
    bias = torch.randn(experts, device="cuda") * 0.1
    image_bias = torch.randn_like(bias) * 0.1
    args = (x, w, topk, shared, 1 if shared else 0, 1.5, 0, "sqrtsoftplus")
    kwargs = dict(mask=mask, bias=bias, image_bias=image_bias, image_token_mask=image)

    def buffers():
        k = topk + int(shared)
        return SimpleNamespace(
            x=torch.full((capacity, hidden), float("nan"), device="cuda").to(torch.float8_e4m3fn),
            sf=torch.full((capacity, hidden // 128), -1.0, device="cuda"),
            ids=torch.full((capacity, k), -2, device="cuda", dtype=torch.int64),
            weights=torch.full((capacity, k), -1.0, device="cuda"),
        )

    return args, kwargs, buffers


def run(args, kwargs, b, fused):
    t = args[0].shape[0]
    if fused:
        result = deep_gemm.bf16_mega_gate(*args, **kwargs, out=(b.ids, b.weights), pre_dispatch_out=(b.x, b.sf))
        assert result[0] is b.ids and result[1] is b.weights
    else:
        ids, weights = b.ids[:t], b.weights[:t]
        deep_gemm.bf16_mega_gate(*args, **kwargs, out=(ids, weights))
        deep_gemm.mega_moe_pre_dispatch_sm90(args[0], ids if t else ids.to(torch.int32), weights, b.x, b.sf, b.ids, b.weights, t,
                                             routed_scaling_factor=1.0)


def check(a, b, t, args, kwargs):
    assert torch.equal(a.x[:t].view(torch.uint8), b.x[:t].view(torch.uint8))
    for lhs, rhs in ((a.sf[:t], b.sf[:t]), (a.ids[t:], b.ids[t:]), (a.weights[t:], b.weights[t:])):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    assert (a.ids[t:] == -1).all() and (a.weights[t:] == 0).all()
    prefill = t and not args[3] and deep_gemm.get_bf16_mega_gate_config(t, args[0].shape[1], args[1].shape[0], args[2]).get("prefill_handoff", False)
    if not prefill:
        torch.testing.assert_close(a.ids, b.ids, rtol=0, atol=0)
        torch.testing.assert_close(a.weights, b.weights, rtol=0, atol=0)
        return
    valid = kwargs["mask"]
    assert (a.ids[:t][~valid] == -1).all() and (a.weights[:t][~valid] == 0).all()
    if not valid.any():
        return
    logits = args[0][valid].double() @ args[1].double().T
    scores = torch.nn.functional.softplus(logits).sqrt()
    if args[7] == "sigmoid":
        scores = logits.sigmoid()
    elif args[7] == "identity":
        scores = logits
    bias = kwargs["bias"]
    image_bias = kwargs["image_bias"]
    image_mask = kwargs["image_token_mask"]
    if bias is None:
        bias = torch.zeros(args[1].shape[0], device=logits.device)
    if image_bias is None:
        image_bias = bias
    if image_mask is None:
        image_mask = torch.zeros_like(valid)
    ranking = scores + torch.where(image_mask[valid, None], image_bias, bias).double()
    # The same limits as test_sm90_mega_gate._check; only the FP32 reduction
    # order changes between the Split-K projection and native full-K GEMM.
    expected_ranks = ranking.topk(args[2], dim=1).values
    for output in (a, b):
        ids, weights = output.ids[:t][valid], output.weights[:t][valid]
        assert ((ids >= 0) & (ids < args[1].shape[0])).all()
        assert (ids.sort(dim=1).values.diff(dim=1) != 0).all()
        torch.testing.assert_close(ranking.gather(1, ids), expected_ranks, atol=3e-6, rtol=2e-5)
        selected = scores.gather(1, ids)
        torch.testing.assert_close(weights.double(), selected / (selected.sum(1, keepdim=True) + 1e-20) * args[5],
                                   atol=2e-6, rtol=2e-5)
    same = (a.ids[:t][valid].sort(1).values == b.ids[:t][valid].sort(1).values).all(1)
    print("PREFILL_EXPERT_SET_AGREEMENT", t, int(same.sum()), same.numel(), flush=True)


@torch.no_grad()
def test_sm90_gate_pre_dispatch():
    if not available():
        return
    torch.manual_seed(918)
    for t in (0, 1, 16, 32, 33, 64, 65, 97, 128, 129, 193, 256, 257, 513, 1024, 2048, 4096, 8192, 8193):
        args, kwargs, buffers = fixture(t, shared=t in (33, 257))
        args[0][~kwargs["mask"]] = float("nan")
        actual, expected = buffers(), buffers()
        run(args, kwargs, expected, False)
        run(args, kwargs, actual, True)
        check(actual, expected, t, args, kwargs)
        print("PRE_DISPATCH_OK", t, flush=True)
    # The output contract also holds when persistence is disabled.
    sms, deterministic = deep_gemm.get_num_sms(), deep_gemm.get_deterministic_algorithms()
    try:
        for force_deterministic in (False, True):
            deep_gemm.set_num_sms(64 if not force_deterministic else sms)
            deep_gemm.use_deterministic_algorithms(force_deterministic)
            args, kwargs, buffers = fixture(32)
            a, b = buffers(), buffers()
            run(args, kwargs, b, False); run(args, kwargs, a, True)
            check(a, b, 32, args, kwargs)
    finally:
        deep_gemm.set_num_sms(sms)
        deep_gemm.use_deterministic_algorithms(deterministic)


@torch.no_grad()
def _check_pre_dispatch_graphs(token_counts):
    torch.manual_seed(919)
    graphs, fixtures = [], []
    for t in token_counts:
        args, kwargs, buffers = fixture(t)
        a, b = buffers(), buffers()
        run(args, kwargs, a, True)  # Warm the JIT on the main stream.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        # First use of this auxiliary stream occurs inside capture.
        with torch.cuda.graph(graph, stream=stream):
            run(args, kwargs, a, True)
            run(args, kwargs, a, True)
        graphs.append((graph, stream))
        fixtures.append((args, kwargs, a, b))
    for _ in range(4):
        for args, kwargs, a, b in fixtures:
            args[0].normal_().mul_(1 / math.sqrt(args[0].shape[1]))
        for (graph, stream), (args, _, _, _) in zip(graphs, fixtures):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
        torch.cuda.synchronize()
        for args, kwargs, a, b in fixtures:
            run(args, kwargs, b, False)
            check(a, b, args[0].shape[0], args, kwargs)


def test_sm90_gate_pre_dispatch_graphs():
    if available():
        _check_pre_dispatch_graphs((32, 129, 4096, 8193))


def test_sm90_gate_pre_dispatch_shared_pipeline():
    if not available():
        return
    sms, pdl = deep_gemm.get_num_sms(), deep_gemm.get_pdl()
    config = deep_gemm.get_bf16_mega_gate_config(16384, 5120, 384, 6)
    if not config.get("fused_shared_quantization", False):
        print("SHARED_PIPELINE_SKIPPED: launch does not use shared quantization", flush=True)
        return
    try:
        for budget in sorted({128, sms}):
            deep_gemm.set_num_sms(budget)
            for tokens in (16384, 16385):
                config = deep_gemm.get_bf16_mega_gate_config(tokens, 5120, 384, 6)
                tiles = math.ceil(tokens / config["block_tokens"])
                rounds = math.ceil(tiles / config["num_workers"])
                assert config.get("prefill_handoff") and config.get("fused_shared_quantization")
                assert rounds >= 4, (tokens, config, rounds)
                print("SHARED_PIPELINE_GEOMETRY", tokens, budget, rounds, config, flush=True)
            for enabled in (False, True):
                deep_gemm.set_pdl(enabled)
                _check_pre_dispatch_graphs((16384, 16385))
    finally:
        deep_gemm.set_num_sms(sms)
        deep_gemm.set_pdl(pdl)


@torch.no_grad()
def test_sm90_gate_pre_dispatch_quantization_bits():
    if not available():
        return
    args, kwargs, buffers = fixture(4096)
    # All BF16 encodings, including +/-0, infinities, NaNs, and subnormals.
    bits = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.uint16)
    args[0].view(torch.uint16).copy_(bits.repeat(args[0].numel() // bits.numel()).view_as(args[0]))
    kwargs["mask"].zero_()
    a, b = buffers(), buffers()
    run(args, kwargs, b, False); run(args, kwargs, a, True)
    check(a, b, args[0].shape[0], args, kwargs)


@torch.no_grad()
def test_sm90_gate_pre_dispatch_scoring():
    if not available():
        return
    for scoring in ("identity", "sigmoid", "sqrtsoftplus"):
        for topk in (1, 4, 8):
            args, kwargs, buffers = fixture(4097, topk=topk)
            args = (*args[:7], scoring)
            kwargs.update(bias=None, image_bias=None, image_token_mask=None)
            a, b = buffers(), buffers()
            run(args, kwargs, b, False); run(args, kwargs, a, True)
            check(a, b, args[0].shape[0], args, kwargs)


def test_sm90_gate_pre_dispatch_pdl():
    if not available():
        return
    previous = deep_gemm.get_pdl()
    try:
        deep_gemm.set_pdl(True)
        test_sm90_gate_pre_dispatch_graphs()
    finally:
        deep_gemm.set_pdl(previous)


@torch.no_grad()
def test_sm90_gate_draft_pre_dispatch_graphs():
    if not available() or deep_gemm.get_num_sms() < 128:
        return
    torch.manual_seed(920)
    for hidden, experts, topk, counts in (
        (5120, 128, 3, (16, 32, 64, 75, 80, 128)),
        (4096, 256, 8, (80,)),
        (5120, 512, 4, (80,)),
    ):
        for tokens in counts:
            config = deep_gemm.get_bf16_mega_gate_config(tokens, hidden, experts, topk)
            assert config["persistent"] and config["swap_operands"]
            assert config["num_ctas"] <= deep_gemm.get_num_sms()
            args, kwargs, buffers = fixture(tokens, topk=topk, hidden=hidden, experts=experts)
            kwargs.update(image_bias=None, image_token_mask=None)
            actual, expected = buffers(), buffers()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run(args, kwargs, actual, True)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run(args, kwargs, actual, True)
                run(args, kwargs, actual, True)
            for valid in (tokens, tokens // 2, 0):
                args[0].normal_().mul_(1 / math.sqrt(hidden))
                kwargs["mask"].copy_(torch.arange(tokens, device="cuda") < valid)
                args[0][~kwargs["mask"]] = float("nan")
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                run(args, kwargs, expected, False)
                check(actual, expected, tokens, args, kwargs)


if __name__ == "__main__":
    test_sm90_gate_pre_dispatch()
    test_sm90_gate_pre_dispatch_graphs()
    test_sm90_gate_pre_dispatch_shared_pipeline()
    test_sm90_gate_pre_dispatch_quantization_bits()
    test_sm90_gate_pre_dispatch_scoring()
    test_sm90_gate_pre_dispatch_pdl()
    test_sm90_gate_draft_pre_dispatch_graphs()
    print("SM90 pre-dispatch contract and graph checks passed", flush=True)
