import math

import torch
import torch.nn.functional as F

import deep_gemm


def _inputs(tokens: int, hidden: int, experts: int):
    x = (torch.randn(tokens, hidden, device="cuda") / math.sqrt(hidden)).bfloat16()
    weight = torch.randn(experts, hidden, device="cuda", dtype=torch.bfloat16)
    return x, weight


def _scores(x, weight, scoring):
    logits = x.float() @ weight.float().T
    if scoring == "sqrtsoftplus":
        return F.softplus(logits).sqrt()
    if scoring == "sigmoid":
        return logits.sigmoid()
    return logits


def _check(scores, ranking, ids, weights, scale):
    selected = scores.gather(1, ids)
    torch.testing.assert_close(weights, selected / (selected.sum(dim=1, keepdim=True) + 1e-20) * scale,
                               atol=2e-6, rtol=2e-5)
    expected = ranking.topk(ids.shape[1], dim=1).values
    torch.testing.assert_close(ranking.gather(1, ids), expected, atol=3e-6, rtol=2e-5)
    assert (ids.sort(dim=1).values.diff(dim=1) != 0).all()


@torch.no_grad()
def test_sm90_mega_gate():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return
    torch.manual_seed(713)
    torch.set_float32_matmul_precision("highest")

    for tokens, hidden, experts, topk, scoring in (
        (1, 5120, 384, 6, "sqrtsoftplus"),
        (32, 5120, 384, 6, "sqrtsoftplus"),
        (33, 5120, 384, 6, "sqrtsoftplus"),
        (64, 5120, 384, 6, "sqrtsoftplus"),
        (65, 5120, 384, 6, "sqrtsoftplus"),
        (97, 5120, 384, 6, "sqrtsoftplus"),
        (128, 5120, 384, 6, "sqrtsoftplus"),
        (75, 5120, 128, 3, "sqrtsoftplus"),
        (80, 5120, 128, 3, "sqrtsoftplus"),
        (80, 4096, 256, 8, "sqrtsoftplus"),
        (80, 5120, 512, 4, "sqrtsoftplus"),
        (129, 5120, 384, 6, "sqrtsoftplus"),
        (193, 5120, 384, 6, "sqrtsoftplus"),
        (255, 5120, 384, 6, "sqrtsoftplus"),
        (256, 5120, 384, 6, "sqrtsoftplus"),
        (257, 5120, 384, 6, "sqrtsoftplus"),
        (1023, 5120, 384, 6, "sqrtsoftplus"),
        (1024, 5120, 384, 6, "sqrtsoftplus"),
        (129, 256, 132, 32, "identity"),
        (1985, 5120, 384, 6, "sqrtsoftplus"),
        (2047, 5120, 384, 6, "sqrtsoftplus"),
        (2048, 5120, 384, 6, "sqrtsoftplus"),
        (2049, 5120, 384, 6, "sqrtsoftplus"),
        (4096, 5120, 384, 6, "sqrtsoftplus"),
        (4097, 5120, 384, 6, "sqrtsoftplus"),
        (8193, 5120, 384, 6, "sqrtsoftplus"),
        (65, 256, 4, 4, "sigmoid"),
    ):
        x, weight = _inputs(tokens, hidden, experts)
        bias = torch.randn(experts, device="cuda") * 0.1 if scoring != "identity" else None
        ids, weights = deep_gemm.bf16_mega_gate(x, weight, topk, False, 0, 1.75, 0, scoring, bias=bias)
        scores = _scores(x, weight, scoring)
        _check(scores, scores if bias is None else scores + bias, ids, weights, 1.75)

    tokens, hidden, experts, topk = 67, 256, 132, 6
    x, weight = _inputs(tokens, hidden, experts)
    mask = torch.ones(tokens, device="cuda", dtype=torch.bool)
    mask[-2:] = False
    x[-2:] = float("nan")
    image_mask = torch.zeros_like(mask)
    image_mask[1::2] = True
    bias = torch.randn(experts, device="cuda") * 0.1
    image_bias = torch.randn_like(bias) * 0.1
    fixed = torch.zeros_like(mask)
    fixed[0] = True
    fixed_ids = torch.arange(topk, device="cuda", dtype=torch.int64)
    unmapped = torch.empty((tokens, topk + 1), device="cuda", dtype=torch.int64)[:, :topk]
    unmapped[0] = fixed_ids
    count = torch.full((experts + 1,), 2, device="cuda", dtype=torch.int32)
    physical = torch.arange((experts + 1) * 2, device="cuda", dtype=torch.int32).view(-1, 2)
    out = (torch.empty((tokens, topk + 1), device="cuda", dtype=torch.int64),
           torch.empty((tokens, topk + 1), device="cuda", dtype=torch.float32))
    ids, weights = deep_gemm.bf16_mega_gate(
        x, weight, topk, True, 1, 2.5, 1, "sqrtsoftplus", mask=mask, bias=bias,
        image_bias=image_bias, image_token_mask=image_mask, fix_routing_mask=fixed,
        to_physical_map=physical, logical_count=count, unmapped_topk_idx=unmapped, out=out,
    )
    assert ids is out[0] and weights is out[1]
    scores = _scores(x[:-2], weight, "sqrtsoftplus")
    ranking = scores + torch.where(image_mask[:-2, None], image_bias, bias)
    _check(scores[1:], ranking[1:], unmapped[1:-2], weights[1:-2, :topk], 2.5)
    torch.testing.assert_close(unmapped[0], fixed_ids)
    fixed_scores = scores[0, fixed_ids]
    torch.testing.assert_close(weights[0, :topk], fixed_scores / fixed_scores.sum() * 2.5)
    duplicate = (1 + torch.arange(tokens - 2, device="cuda") * 23333) % 2
    torch.testing.assert_close(ids[:-2, :topk], unmapped[:-2] * 2 + duplicate[:, None])
    torch.testing.assert_close(ids[:-2, topk], experts * 2 + duplicate)
    assert (weights[:-2, topk] == 1).all()
    assert (ids[-2:] == -1).all() and (weights[-2:] == 0).all() and (unmapped[-2:] == -1).all()

    x, weight = _inputs(7, 256, 128)
    random_rows = torch.ones(7, device="cuda", dtype=torch.bool)
    ids, weights = deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0, force_random=random_rows)
    assert ((ids >= 0) & (ids < 128) & (weights > 0)).all()
    assert (ids.sort(dim=1).values.diff(dim=1) != 0).all()
    assert deep_gemm.bf16_mega_gate(x[:0], weight, 6, False, 0, 1.0, 0)[0].shape == (0, 6)

    # Persistent text routing caches routed replica counts in shared memory.
    x, weight = _inputs(65, 5120, 384)
    bias = torch.randn(384, device="cuda") * 0.1
    count = torch.full((384,), 2, device="cuda", dtype=torch.int32)
    physical = torch.arange(768, device="cuda", dtype=torch.int32).view(384, 2)
    logical = torch.empty((65, 6), device="cuda", dtype=torch.int64)
    ids, weights = deep_gemm.bf16_mega_gate(
        x, weight, 6, False, 0, 1.5, 1, "sqrtsoftplus", bias=bias,
        logical_count=count, to_physical_map=physical, unmapped_topk_idx=logical,
    )
    scores = _scores(x, weight, "sqrtsoftplus")
    _check(scores, scores + bias, logical, weights, 1.5)
    replica = (1 + torch.arange(65, device="cuda") * 23333) % 2
    torch.testing.assert_close(ids, logical * 2 + replica[:, None])


@torch.no_grad()
def test_sm90_mega_gate_graph_replay():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return
    torch.manual_seed(289)
    torch.set_float32_matmul_precision("highest")
    x, weight = _inputs(32, 5120, 384)
    out = (torch.empty((32, 6), device="cuda", dtype=torch.int64),
           torch.empty((32, 6), device="cuda", dtype=torch.float32))
    mask = torch.empty(32, device="cuda", dtype=torch.bool)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def gate():
        return deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.0, 0, "sqrtsoftplus", mask=mask, out=out)

    with torch.cuda.stream(stream):
        mask.fill_(True)
        gate()
    stream.synchronize()
    # SGLang may call the warmed kernel on a new auxiliary stream during capture.
    for capture_stream in (stream, torch.cuda.Stream()):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            gate()
            gate()
        for valid in (31, 9, 32, 1, 16):
            x.copy_(_inputs(32, 5120, 384)[0])
            x[valid:] = float("inf")
            mask.copy_(torch.arange(32, device="cuda") < valid)
            graph.replay()
            scores = _scores(x[:valid], weight, "sqrtsoftplus")
            _check(scores, scores, out[0][:valid], out[1][:valid], 1.0)
            assert (out[0][valid:] == -1).all() and (out[1][valid:] == 0).all()


@torch.no_grad()
def test_sm90_mega_gate_persistent_layout():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9 or deep_gemm.get_num_sms() < 128:
        return
    original_deterministic = deep_gemm.get_deterministic_algorithms()
    original_sms = deep_gemm.get_num_sms()
    try:
        deep_gemm.use_deterministic_algorithms(False)
        for tokens in (1, 16, 32, 33, 64, 65, 128, 129, 256, 257, 512, 1023, 1024, 4096, 4097, 8193):
            launch = deep_gemm.get_bf16_mega_gate_config(tokens, 5120, 384, 6)
            decode = launch["swap_operands"]
            assert launch["global_persistent"]
            if tokens <= 128:
                assert decode  # The old 32-token cutoff must not return.
            if tokens >= 4096:
                assert not decode
            assert launch["block_tokens"] % 16 == 0
            assert launch["block_experts"] * launch["num_expert_groups"] == 384
            assert launch["num_cluster_ctas"] == 1
            assert launch["num_router_warps"] == launch["num_threads"] // 32 - (0 if launch.get("prefill_single_kernel") else 8)
            assert launch["num_gate_warpgroups"] == launch["num_router_warps"] // 4
            assert 384 <= launch["num_threads"] <= 1024 and launch["num_threads"] % 128 == 0
            producers = launch["num_expert_groups"] * launch["num_split_k"]
            assert launch["num_ctas"] == launch["num_workers"] * producers <= deep_gemm.get_num_sms()
            assert launch["num_workers"] <= math.ceil(tokens / launch["block_tokens"])
            if decode:
                assert launch["num_router_warps"] in (8, 16)
                assert launch["num_expert_groups"] == 6
                assert launch["num_workers"] * launch["block_tokens"] >= tokens
        # Metadata-only queries stay within the physical device's SM budget.
        deep_gemm.set_num_sms(64)
        assert not deep_gemm.get_bf16_mega_gate_config(128, 5120, 384, 6)["swap_operands"]
        deep_gemm.set_num_sms(128)
        assert deep_gemm.get_bf16_mega_gate_config(128, 5120, 384, 6)["swap_operands"]
    finally:
        deep_gemm.set_num_sms(original_sms)
        deep_gemm.use_deterministic_algorithms(original_deterministic)


@torch.no_grad()
def test_sm90_mega_gate_decode_scoring_graphs():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return
    torch.manual_seed(1193)
    torch.set_float32_matmul_precision("highest")
    for tokens in (33, 128, 129, 257):
        x, weight = _inputs(tokens, 5120, 384)
        image = torch.arange(tokens, device="cuda") % 2 == 0
        image_bias = torch.randn(384, device="cuda") * 0.1
        for scoring in ("sqrtsoftplus", "sigmoid", "identity"):
            def gate():
                return deep_gemm.bf16_mega_gate(
                    x, weight, 6, False, 0, 1.5, 0, scoring,
                    image_bias=image_bias, image_token_mask=image)

            gate()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ids, weights = gate()
            for _ in range(2):
                x.copy_(_inputs(tokens, 5120, 384)[0])
                image.logical_not_()
                graph.replay()
                scores = _scores(x, weight, scoring)
                ranking = scores + torch.where(image[:, None], image_bias, 0)
                _check(scores, ranking, ids, weights, 1.5)


@torch.no_grad()
def test_sm90_mega_gate_decode_topk_ties():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return
    x, weight = _inputs(32, 5120, 384)
    x.zero_()
    # Repeated equal keys exercise lane-head popping and unbiased-value lookup.
    # Top-K=9 also covers the general route beyond the small-sort admission.
    for topk in (1, 6, 8, 9):
        ids, weights = deep_gemm.bf16_mega_gate(
            x, weight, topk, False, 0, 1.5, 0, "sigmoid")
        scores = torch.full((32, 384), 0.5, device="cuda")
        _check(scores, scores, ids, weights, 1.5)
        if topk <= 8:
            expected = torch.arange(topk, device="cuda").expand(32, -1)
            torch.testing.assert_close(ids, expected)


@torch.no_grad()
def test_sm90_mega_gate_persistent_split_k():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9 or deep_gemm.get_num_sms() < 128:
        return
    original_sms = deep_gemm.get_num_sms()
    original_deterministic = deep_gemm.get_deterministic_algorithms()
    try:
        deep_gemm.use_deterministic_algorithms(False)
        for tokens in (1, 16, 32, 33, 512, 1023, 1024, 2048, 4095, 4096, 4097, 8193):
            launch = deep_gemm.get_bf16_mega_gate_config(tokens, 5120, 384, 6)
            assert launch["global_persistent"]
            assert launch["num_split_k"] >= 1
            producers = launch["num_expert_groups"] * launch["num_split_k"]
            assert producers <= original_sms and producers < 128
            assert 5120 % (64 * launch["num_split_k"]) == 0
        for sms in (3, 5, 6, 11, 12, 24, 48):
            deep_gemm.set_num_sms(sms)
            for tokens in (32, 4097):
                launch = deep_gemm.get_bf16_mega_gate_config(tokens, 5120, 384, 6)
                assert not launch["persistent"]
                assert launch["num_split_k"] >= 1 and 5120 % (64 * launch["num_split_k"]) == 0
        deep_gemm.set_num_sms(original_sms)
        deep_gemm.use_deterministic_algorithms(True)
        for tokens in (32, 4097):
            launch = deep_gemm.get_bf16_mega_gate_config(tokens, 5120, 384, 6)
            assert not launch["persistent"] and launch["num_split_k"] == 1
    finally:
        deep_gemm.set_num_sms(original_sms)
        deep_gemm.use_deterministic_algorithms(original_deterministic)


@torch.no_grad()
def test_sm90_mega_gate_parallel_router_graph_replay():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return
    torch.manual_seed(385)
    torch.set_float32_matmul_precision("highest")
    hidden, experts, topk = 5120, 384, 6
    for tokens in (32, 33, 4096, 4097, 8193):
        x, weight = _inputs(tokens, hidden, experts)
        mask = torch.ones(tokens, device="cuda", dtype=torch.bool)
        image = torch.arange(tokens, device="cuda") % 2 == 1
        bias = torch.randn(experts, device="cuda") * 0.1
        image_bias = torch.randn_like(bias) * 0.1
        out = (torch.empty((tokens, topk), device="cuda", dtype=torch.int64),
               torch.empty((tokens, topk), device="cuda", dtype=torch.float32))

        def gate():
            deep_gemm.bf16_mega_gate(x, weight, topk, False, 0, 1.5, 0, "sqrtsoftplus",
                                    mask=mask, bias=bias, image_bias=image_bias, image_token_mask=image, out=out)

        gate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gate()
            gate()
        for valid in (tokens, tokens - 1, tokens // 2, 0, tokens):
            x.copy_(_inputs(tokens, hidden, experts)[0])
            x[valid:] = float("nan")
            mask.copy_(torch.arange(tokens, device="cuda") < valid)
            image.logical_not_()
            graph.replay()
            if valid:
                scores = _scores(x[:valid], weight, "sqrtsoftplus")
                ranking = scores + torch.where(image[:valid, None], image_bias, bias)
                _check(scores, ranking, out[0][:valid], out[1][:valid], 1.5)
            assert (out[0][valid:] == -1).all() and (out[1][valid:] == 0).all()


@torch.no_grad()
def test_sm90_mega_gate_prefill_concurrent_graphs():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9 or deep_gemm.get_num_sms() < 128:
        return
    torch.manual_seed(986)
    torch.set_float32_matmul_precision("highest")
    original_deterministic = deep_gemm.get_deterministic_algorithms()
    try:
        deep_gemm.use_deterministic_algorithms(False)
        # Both persistent grids fit together; their cold captures own distinct barriers.
        cases = []
        capture_stream = torch.cuda.Stream()
        for tokens, topk in ((512, 6), (513, 32)):
            x, weight = _inputs(tokens, 5120, 384)
            bias = torch.randn(384, device="cuda") * 0.1
            mask = torch.ones(tokens, device="cuda", dtype=torch.bool)
            out = (torch.empty((tokens, topk), device="cuda", dtype=torch.int64),
                   torch.empty((tokens, topk), device="cuda", dtype=torch.float32))

            def run(x=x, weight=weight, topk=topk, bias=bias, mask=mask, out=out):
                deep_gemm.bf16_mega_gate(x, weight, topk, False, 0, 1.5, 0, "sqrtsoftplus",
                                        bias=bias, mask=mask, out=out)

            run()
            capture_stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                run()
                run()
            capture_stream.synchronize()
            cases.append((x, weight, bias, mask, out, graph, torch.cuda.Stream()))
        for replay in range(3):
            for x, weight, bias, mask, out, graph, stream in cases:
                x.copy_(_inputs(x.shape[0], 5120, 384)[0])
                mask.copy_(torch.arange(x.shape[0], device="cuda") % 3 != replay)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    graph.replay()
            for x, weight, bias, mask, out, graph, stream in cases:
                stream.synchronize()
                scores = _scores(x[mask], weight, "sqrtsoftplus")
                _check(scores, scores + bias, out[0][mask], out[1][mask], 1.5)
                assert (out[0][~mask] == -1).all() and (out[1][~mask] == 0).all()
    finally:
        deep_gemm.use_deterministic_algorithms(original_deterministic)


@torch.no_grad()
def test_sm90_mega_gate_persistent_routing_controls():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9 or deep_gemm.get_num_sms() < 128:
        return
    torch.manual_seed(1189)
    torch.set_float32_matmul_precision("highest")
    original_deterministic = deep_gemm.get_deterministic_algorithms()
    try:
        deep_gemm.use_deterministic_algorithms(False)
        # More than two waves exercise ready/empty phase reuse, including an odd tail.
        tokens, hidden, experts, topk, scale = 8193, 5120, 384, 6, 1.5
        x, weight = _inputs(tokens, hidden, experts)
        row = torch.arange(tokens, device="cuda")
        mask = torch.ones(tokens, device="cuda", dtype=torch.bool)
        image = row % 2 == 1
        fixed = torch.zeros_like(mask)
        random = torch.ones_like(mask)
        fixed_ids = torch.arange(topk, device="cuda").expand(tokens, -1)
        unmapped = fixed_ids.clone()
        bias = torch.randn(experts, device="cuda") * 0.1
        image_bias = torch.randn_like(bias) * 0.1
        out = (torch.empty_like(unmapped), torch.empty((tokens, topk), device="cuda"))

        def run():
            deep_gemm.bf16_mega_gate(
                x, weight, topk, False, 0, scale, 0, "sqrtsoftplus", out=out,
                mask=mask, bias=bias, image_bias=image_bias, image_token_mask=image,
                fix_routing_mask=fixed, force_random=random, unmapped_topk_idx=unmapped,
            )

        run()
        random_reference = tuple(v.clone() for v in out)
        assert ((out[0] >= 0) & (out[0] < experts)).all()
        assert (out[0].sort(dim=1).values.diff(dim=1) > 0).all()
        random.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
            run()
        for mode in ("mixed", "masked", "random", "fixed", "mixed"):
            x.copy_(_inputs(tokens, hidden, experts)[0])
            image.logical_not_()
            mask.copy_(row % 7 != 0 if mode == "mixed" else torch.full_like(mask, mode != "masked"))
            random.copy_(row % 5 == 0 if mode == "mixed" else torch.full_like(random, mode == "random"))
            fixed.copy_(row % 3 == 0 if mode == "mixed" else torch.full_like(fixed, mode == "fixed"))
            unmapped.copy_(fixed_ids)
            out[0].fill_(-2)
            out[1].fill_(float("nan"))
            graph.replay()
            normal = mask & ~random & ~fixed
            if normal.any():
                scores = _scores(x[normal], weight, "sqrtsoftplus")
                ranking = scores + torch.where(image[normal, None], image_bias, bias)
                _check(scores, ranking, out[0][normal], out[1][normal], scale)
            fixed_rows = mask & ~random & fixed
            if fixed_rows.any():
                scores = _scores(x[fixed_rows], weight, "sqrtsoftplus").gather(1, fixed_ids[fixed_rows])
                torch.testing.assert_close(out[0][fixed_rows], fixed_ids[fixed_rows], atol=0, rtol=0)
                torch.testing.assert_close(out[1][fixed_rows], scores / scores.sum(1, keepdim=True) * scale,
                                           atol=2e-6, rtol=2e-5)
            random_rows = mask & random
            for actual, reference in zip(out, random_reference):
                torch.testing.assert_close(actual[random_rows], reference[random_rows], atol=0, rtol=0)
            assert (out[0][~mask] == -1).all() and (out[1][~mask] == 0).all()
    finally:
        deep_gemm.use_deterministic_algorithms(original_deterministic)


@torch.no_grad()
def test_sm90_mega_gate_fallback():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9 or deep_gemm.get_num_sms() < 6:
        return
    original_sms = deep_gemm.get_num_sms()
    original_deterministic = deep_gemm.get_deterministic_algorithms()
    torch.manual_seed(751)
    torch.set_float32_matmul_precision("highest")
    try:
        deep_gemm.set_num_sms(6)
        deep_gemm.use_deterministic_algorithms(False)
        x, weight = _inputs(8193, 5120, 384)
        bias = torch.randn(384, device="cuda") * 0.1
        launch = deep_gemm.get_bf16_mega_gate_config(8193, 5120, 384, 6)
        assert not launch["persistent"] and launch["num_cluster_ctas"] == 2
        ids, weights = deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.5, 0, "sqrtsoftplus", bias=bias)
        scores = _scores(x, weight, "sqrtsoftplus")
        _check(scores, scores + bias, ids, weights, 1.5)

        deep_gemm.set_num_sms(original_sms)
        deep_gemm.use_deterministic_algorithms(True)
        first = deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.5, 0, "sqrtsoftplus", bias=bias)
        second = deep_gemm.bf16_mega_gate(x, weight, 6, False, 0, 1.5, 0, "sqrtsoftplus", bias=bias)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        _check(scores, scores + bias, first[0], first[1], 1.5)

        if original_sms >= 96:
            deep_gemm.set_num_sms(96)
            deep_gemm.use_deterministic_algorithms(False)
            for tokens in (33, 64):
                x, weight = _inputs(tokens, 5120, 384)
                ids, weights = deep_gemm.bf16_mega_gate(
                    x, weight, 6, False, 0, 1.5, 0, "sqrtsoftplus", bias=bias)
                scores = _scores(x, weight, "sqrtsoftplus")
                _check(scores, scores + bias, ids, weights, 1.5)
    finally:
        deep_gemm.set_num_sms(original_sms)
        deep_gemm.use_deterministic_algorithms(original_deterministic)


if __name__ == "__main__":
    assert torch.cuda.get_device_capability()[0] == 9, "Run this suite on SM90"
    test_sm90_mega_gate()
    test_sm90_mega_gate_graph_replay()
    test_sm90_mega_gate_persistent_layout()
    test_sm90_mega_gate_decode_scoring_graphs()
    test_sm90_mega_gate_decode_topk_ties()
    test_sm90_mega_gate_persistent_split_k()
    test_sm90_mega_gate_parallel_router_graph_replay()
    test_sm90_mega_gate_prefill_concurrent_graphs()
    test_sm90_mega_gate_persistent_routing_controls()
    test_sm90_mega_gate_fallback()
    print("SM90 MegaGate correctness and CUDA graph replay passed")
