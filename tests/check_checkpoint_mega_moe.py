"""EP8 checkpoint oracle. Run with torchrun --nproc-per-node=8 and the checkpoint path."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8


def read_expert(checkpoint, weight_map, layer, expert):
    def read(projection, suffix):
        name = f"model.layers.{layer}.mlp.experts.{expert}.{projection}.{suffix}"
        with safe_open(checkpoint / weight_map[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).cuda()

    result = []
    for projection in ("gate_proj", "up_proj", "down_proj"):
        packed = read(projection, "weight").view(torch.int8)
        scale = read(projection, "weight_scale_inv")
        if scale.dtype == torch.uint8:
            scale = scale.view(torch.float8_e8m0fnu)
        result.append((packed, scale.float()))
    return result


def dequant_weight(w, scale):
    # Decode both E2M1 nibbles without using the fused runner's transform.
    codes = torch.stack((w & 15, (w >> 4) & 15), -1).reshape(w.shape[0], -1).long()
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=w.device)
    values = lut[codes & 7] * torch.where(codes < 8, 1., -1.)
    return (values.view(*scale.shape, 32) * scale.unsqueeze(-1)).flatten(1)


def padded_expert(w, s, local_experts, slot):
    n, half_k = w.shape
    packed = w.new_zeros(local_experts, n, half_k)
    packed[slot].copy_(w)
    sf = s.new_ones(local_experts, *s.shape)
    sf[slot].copy_(s)
    return packed, deep_gemm.transform_sf_into_required_layout(sf, n, 2 * half_k, (1, 32), local_experts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layer", type=int, default=10)
    parser.add_argument("--rows", type=int, default=16)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    rank, world = group.rank(), group.size()
    assert world == 8
    checkpoint = args.checkpoint
    config = json.loads((checkpoint / "config.json").read_text())
    config = config.get("text_config", config.get("llm_config", config))
    assert config["num_experts_per_tok"] == 8 and config["power_adaptive_m"] == 3.5
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    local_experts = config["num_experts"] // world
    slot = rank  # Also exercise nonzero local expert offsets.
    (gate, gs), (up, us), (down, ds) = read_expert(checkpoint, index, args.layer, rank * local_experts + slot)
    hidden, intermediate = down.shape[0], gate.shape[0]
    limits = config.get("expert_swiglu_limit_list")
    clamp = limits[args.layer] or None if limits is not None else None

    rows = args.rows
    # All ranks reconstruct identical source rows; each owns one real destination expert.
    rng = torch.Generator(device="cuda").manual_seed(20261128)
    x = torch.randn(world * rows, hidden, generator=rng, device="cuda").bfloat16()
    p = torch.randn(world * rows, world, generator=rng, device="cuda").softmax(-1)
    ids = (torch.arange(world, device="cuda") * (local_experts + 1)).expand(world * rows, world).clone()
    ids[::7, 1::2] = -1
    ids[0] = -1
    q, scaled = per_token_cast_to_fp8(x, True, gran_k=32)
    q_ref = (q.float().view(*scaled.shape, 32) * scaled.unsqueeze(-1)).flatten(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    g = (q_ref @ dequant_weight(gate, gs).T).bfloat16().float()
    u = (q_ref @ dequant_weight(up, us).T).bfloat16().float()
    positive = torch.where(g > 0, g, 1.)
    numerator = torch.where(g > 0, ((3.5 / (positive.sqrt() + 1)) * positive.log()).exp(), g)
    act = numerator / (1 + (-g).exp())
    if clamp is not None:
        act = act.clamp(max=clamp)
        u = u.clamp(-clamp, clamp)
    act = (act * u).bfloat16().float().view(world * rows, -1, 32)
    scale = (act.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30).log2().ceil().exp2()
    act = ((act / scale).to(torch.float8_e4m3fn).float() * scale).flatten(1)
    oracle = (act @ dequant_weight(down, ds).T).bfloat16().float()
    oracle *= torch.where(ids[:, rank] >= 0, p[:, rank], 0.)[:, None]
    dist.all_reduce(oracle)
    section = slice(rank * rows, (rank + 1) * rows)
    oracle = oracle[section].bfloat16().float()
    w13, w2 = deep_gemm.transform_weights_for_mega_moe(
        padded_expert(torch.cat((gate, up)), torch.cat((gs, us)), local_experts, slot),
        padded_expert(down, ds, local_experts, slot),
        activation="powlu_3p5",
    )
    b = deep_gemm.get_symm_buffer_for_mega_moe(
        group, config["num_experts"], rows, world, hidden, intermediate, activation="powlu_3p5"
    )
    xq, xs = per_token_cast_to_fp8(x[section], True, gran_k=32, use_packed_ue8m0=True)
    b.x[:rows].view(torch.uint8).copy_(xq.view(torch.uint8))
    b.x_sf[:rows].copy_(xs)
    b.topk_idx[:rows].copy_(ids[section])
    b.topk_weights[:rows].copy_(p[section])
    out = torch.empty_like(x[section])
    deep_gemm.fp8_fp4_mega_moe(out, w13, w2, b, activation="powlu_3p5", activation_clamp=clamp, fast_math=False)
    y = out.float()
    error = y - oracle
    norms = torch.stack((error.square().sum(), oracle.square().sum(), y.square().sum(), (y * oracle).sum()))
    dist.all_reduce(norms)
    rel = (norms[0] / norms[1]).sqrt().item()
    cos = (norms[3] / (norms[1] * norms[2]).sqrt()).item()
    max_abs = error.abs().max()
    dist.all_reduce(max_abs, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f"layer={args.layer} real_experts={world} rows={rows * world} clamp={clamp} "
              f"relative_rms={rel:.7f} cosine={cos:.7f} max_abs={max_abs.item():.7f}", flush=True)
    assert rel < .01 and cos > .9999, (rel, cos)
    dist.barrier()
    b.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
