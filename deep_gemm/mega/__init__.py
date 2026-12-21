import os
import torch
import types
import warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional, Union
from ..utils.math import align

# noinspection PyBroadException
try:
    # noinspection PyProtectedMember
    import torch.distributed._symmetric_memory as symm_mem
    import torch.distributed as dist
except Exception as exception:
    print(f'Failed to load mega kernels, please check your PyTorch version: {exception}')

from .. import _C
from .sm90_fp8_fp4 import (
    SM90FP8FP4SymmBuffer,
    fp8_mxfp4_mega_moe,
    expand_mxfp4_mega_moe_weights,
    build_mxfp4_mega_moe_expert_mask,
)
from .mxfp4 import transform_weights_for_fp8_mxfp4_mega_moe_sm90


_MEGA_MOE_ACTIVATIONS = frozenset(('swiglu', 'swigluoai', 'situ', 'powlu_3p5', 'relu2'))


def _check_legacy_fp4_acts_env() -> None:
    """The fork's `DG_USE_FP4_ACTS` / `DG_USE_MXF4_KIND` env vars are superseded by
    `mma_type`, and are refused rather than ignored.

    They cannot be silently remapped. `DG_USE_FP4_ACTS` selected FP4 activations under
    `kind::mxf8f6f4` while leaving weights in the gran-8 *unpacked* gate/up interleave;
    the equivalent typed kinds (`mxf4xmxf4` / `nvfp4xnvfp4`) are dense `kind::mxf4` and
    need the gran-16 *packed* interleave from `_interleave_weights_packed_fp4`. Honouring
    the env var here would leave a caller who does not also pass `mma_type` to
    `transform_weights_for_mega_moe` handing packed-layout kernels unpacked weights —
    silently wrong results. Fail loudly instead.
    """
    for name in ('DG_USE_FP4_ACTS', 'DG_USE_MXF4_KIND'):
        if int(os.environ.get(name, '0')) != 0:
            raise RuntimeError(
                f'`{name}` is no longer supported; it is replaced by the symmetric '
                f"buffer's `mma_type`. Pass mma_type='mxf4xmxf4' (per-32 UE8M0 scales) "
                f"or 'nvfp4xnvfp4' (per-16 UE4M3) to get_symm_buffer_for_mega_moe(), and "
                f'the SAME mma_type to transform_weights_for_mega_moe() — the FP4 kinds '
                f'need the packed gate/up interleave, so weights transformed without it '
                f'would be laid out wrongly.'
            )


_DEFAULT_SF_GRAN_K = {'fp8xfp4': 32, 'fp8xfp8': 32, 'mxf4xmxf4': 32, 'nvfp4xnvfp4': 16, 'bf16xbf16': 0}


def _recipe_gran_k(recipe: Optional[Tuple[int, int, int]],
                   recipe_a: Optional[Tuple[int, int]],
                   mma_type: str) -> int:
    if recipe_a is not None:
        return recipe_a[1]
    if recipe is not None:
        return recipe[2]
    return _DEFAULT_SF_GRAN_K[mma_type]


class SymmBuffer:
    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str = 'swiglu',
                 recipe: Optional[Tuple[int, int, int]] = None,
                 recipe_a: Optional[Tuple[int, int]] = None,
                 recipe_b: Optional[Tuple[int, int]] = None,
                 base: Optional['SymmBuffer'] = None,
                 gather_output: bool = False):
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())
        assert activation in _MEGA_MOE_ACTIVATIONS, f'Unsupported activation `{activation}`'
        if activation == 'powlu_3p5':
            assert mma_type == 'fp8xfp4' and num_shared_experts == 0, \
                '`powlu_3p5` requires routed FP8 x FP4 experts'
        assert activation != 'situ' or mma_type in ('fp8xfp4', 'fp8xfp8', 'nvfp4xnvfp4'), \
            '`situ` activation is supported only for `fp8xfp4`, `fp8xfp8` and `nvfp4xnvfp4` MegaMoE'
        assert activation != 'relu2' or (mma_type in ('fp8xfp4', 'fp8xfp8', 'nvfp4xnvfp4') and num_shared_experts == 0), \
            '`relu2` activation is supported only for `fp8xfp4`, `fp8xfp8` and `nvfp4xnvfp4` MegaMoE without shared experts'
        _check_legacy_fp4_acts_env()
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation

        # Allocate or reuse a symmetric buffer; the recipe's K granularity sizes every SF view
        layout_args = (group.size(), num_experts,
                       num_max_tokens_per_rank, num_topk,
                       hidden, intermediate_hidden,
                       mma_type, activation,
                       num_shared_experts, recipe, recipe_a, recipe_b)
        num_bytes = _C.get_symm_buffer_size_for_mega_moe(*layout_args)
        # `gather_output` appends every rank's output rows at the end of the buffer for `broadcast_y`
        num_gathered_bytes = group.size() * num_max_tokens_per_rank * hidden * 2 if gather_output else 0
        num_bytes = align(num_bytes, 128) + num_gathered_bytes
        if base is None:
            allocator = torch if group.size() == 1 else symm_mem
            self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device='cuda')
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if group.size() == 1
                else symm_mem.rendezvous(self.buffer, group=group)
            )
            self.buffer.zero_()
            self.group.barrier()
            torch.cuda.synchronize()
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, \
                'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, \
                (f'The reused Mega MoE config requires {num_bytes} bytes, '
                 f'but the symmetric buffer only has {base.buffer.nbytes} bytes')
            assert num_gathered_bytes == 0 or base.gathered_y is not None, 'The reused buffer has no gathered output'
            # SM100 dispatch polls source slots that must start zeroed; a different slot extent would overlap
            # another config's per-call metadata
            assert torch.cuda.get_device_capability()[0] < 10 or \
                num_experts * num_max_tokens_per_rank == base.num_experts * base.num_max_tokens_per_rank, \
                (f'The reused Mega MoE config needs `num_experts * num_max_tokens_per_rank` '
                 f'({num_experts} x {num_max_tokens_per_rank}) equal to the base buffer\'s '
                 f'({base.num_experts} x {base.num_max_tokens_per_rank})')
            self.buffer = base.buffer
            self.handle = base.handle
        self.gathered_y = (self.buffer[self.buffer.nbytes - num_gathered_bytes:].view(torch.bfloat16).view(-1, hidden)
                           if gather_output else None)

        # Create input buffer views; absent ones (BF16 SFs, no shared experts) are empty byte tensors
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf,
         self.x_scales) = _C.slice_symm_buffer_for_mega_moe(self.buffer, *layout_args)
        self.recipe = recipe
        self.recipe_a = recipe_a
        self.recipe_b = recipe_b

    def destroy(self):
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = None
        self.x_sf = None
        self.topk_idx = None
        self.topk_weights = None
        self.shared_l1_acts = None
        self.shared_l1_acts_sf = None
        self.shared_l2_acts = None
        self.shared_l2_acts_sf = None
        self.l1_acts = None
        self.l1_acts_sf = None
        self.l2_acts = None
        self.l2_acts_sf = None
        self.x_scales = None
        self.gathered_y = None


# TODO: remove this function
def get_symm_buffer_for_mega_moe(group: dist.ProcessGroup,
                                 num_experts: int,
                                 num_max_tokens_per_rank: int, num_topk: int,
                                 hidden: int, intermediate_hidden: int,
                                 num_shared_experts: int = 0,
                                 use_fp8_dispatch: Union[bool, None] = None,
                                 mma_type: str = 'fp8xfp4',
                                 activation: str = 'swiglu',
                                 recipe: Optional[Tuple[int, int, int]] = None,
                                 recipe_a: Optional[Tuple[int, int]] = None,
                                 recipe_b: Optional[Tuple[int, int]] = None) -> SymmBuffer:
    # Backward compat: derive `mma_type` from `use_fp8_dispatch` if provided
    if use_fp8_dispatch is not None:
        assert use_fp8_dispatch == (mma_type.split('x')[0] == 'fp8')
        warnings.warn(
            f'`use_fp8_dispatch` will be deprecated in the future, please use `mma_type`',
            DeprecationWarning, stacklevel=3
        )

    return SymmBuffer(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        num_shared_experts,
        mma_type=mma_type, activation=activation,
        recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b
    )


def _interleave_weights(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # [gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]
    # Unsqueeze for 2D
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)

    # Transpose
    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // gran, gran, *rest)
    up = t[:, half:].reshape(g, half // gran, gran, *rest)
    result = torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _interleave_weights_packed_fp4(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)

    g, n, *rest = t.shape
    half = n // 2
    assert half % 16 == 0
    gate = t[:, :half].reshape(g, half // 16, 16, *rest)
    up = t[:, half:].reshape(g, half // 16, 16, *rest)
    result = torch.cat([gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]], dim=2)
    result = torch.empty_like(t).copy_(result.reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _transpose_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    # Unsqueeze for 2D
    assert sf.dtype == torch.int and sf.dim() in (2, 3)
    squeeze_group_dim = sf.dim() == 2
    if squeeze_group_dim:
        sf = sf.unsqueeze(0)

    # Transpose
    num_groups, mn, packed_sf_k = sf.shape
    assert mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    result = torch.empty_like(sf).copy_(result)
    return result.squeeze(0) if squeeze_group_dim else result


# Non-gated NVFP4 ReLU2: one epilogue warp holds 32 hidden units (TMEM lanes) of one 128-unit tile and quantizes them as two
# 16-unit blocks per token. The epilogue packs FP4 bytes straight from its registers, so the W1 rows (and W1 SF rows) of every
# group of 32 are permuted such that lane `L` computes natural unit `_relu2_lane_to_unit()[L]`. The one mechanism, 'B'
# (`kRelu2ScaleMech == 2`), has lane `r + 8 * s` hold unit `4 * r + s`
_RELU2_SCALE_MECHS = {'B': 2}


def _relu2_lane_to_unit(mech: str) -> List[int]:
    assert mech in _RELU2_SCALE_MECHS, f'`relu2_row_perm` must be one of {tuple(_RELU2_SCALE_MECHS)}, got {mech!r}'
    lane_to_unit = [0] * 32
    for r in range(8):
        for s in range(4):
            lane_to_unit[r + 8 * s] = 4 * r + s
    return lane_to_unit


def _relu2_permute_rows(t: torch.Tensor, mech: str) -> torch.Tensor:
    # Permute dim 1 (rows: weights `[E, N, K / 2]` or SFs `[E, N, K / 64]`) within groups of 32: new row L <- old row lane_to_unit[L]
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    n = t.size(1)
    assert n % 32 == 0
    lane_to_unit = torch.tensor(_relu2_lane_to_unit(mech), dtype=torch.long, device=t.device)
    index = (torch.arange(0, n, 32, device=t.device)[:, None] + lane_to_unit[None, :]).reshape(-1)
    # Move bytes, not FP4 values: packed FP4 dtypes do not all support indexing
    raw = t.view(torch.uint8) if t.element_size() == 1 and t.dtype != torch.uint8 else t
    result = torch.empty_like(t)
    (result.view(torch.uint8) if raw is not t else result).copy_(raw.index_select(1, index))
    return result.squeeze(0) if squeeze_group_dim else result


def transform_weights_for_mega_moe(
    l1_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    l2_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    activation: str = 'swiglu',
    mma_type: str = 'fp8xfp4',
    relu2_row_perm: Optional[str] = None
) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
           Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    assert activation in _MEGA_MOE_ACTIVATIONS, f'Unsupported activation `{activation}`'
    if activation == 'powlu_3p5':
        assert mma_type == 'fp8xfp4' and isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), \
            '`powlu_3p5` requires quantized FP8 x FP4 MegaMoE weights'
    assert activation != 'situ' or (
        isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple)
    ), '`situ` activation needs quantized (weight, sf) MegaMoE weights'
    assert relu2_row_perm is None or (activation == 'relu2' and mma_type == 'nvfp4xnvfp4'), \
        '`relu2_row_perm` applies only to `relu2` with `nvfp4xnvfp4`'
    if activation == 'relu2' and mma_type == 'nvfp4xnvfp4':
        assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), \
            '`relu2` activation needs quantized (weight, sf) MegaMoE weights'
        assert relu2_row_perm in _RELU2_SCALE_MECHS, \
            f'NVFP4 `relu2` needs `relu2_row_perm` in {tuple(_RELU2_SCALE_MECHS)} matching the kernel call\'s `relu2_scale_mech`'
        # L1: permute weight and SF rows in groups of 32, then transpose SF for UTCCP; L2 only transposes its SF
        return ((_relu2_permute_rows(l1_weights[0], relu2_row_perm),
                 _transpose_sf_for_utccp(_relu2_permute_rows(l1_weights[1], relu2_row_perm))),
                (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1])))
    if activation == 'relu2':
        assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple) and mma_type in ('fp8xfp4', 'fp8xfp8'), \
            '`relu2` activation needs quantized (weight, sf) `fp8xfp4`, `fp8xfp8` or `nvfp4xnvfp4` MegaMoE weights'
        return ((l1_weights[0], _transpose_sf_for_utccp(l1_weights[1])),
                (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1])))
    if isinstance(l1_weights, tuple):
        # FP8/MXFP4/NVFP4: interleave gate/up for weight and SF, then transpose L1 SF for UTCCP.
        interleave = _interleave_weights_packed_fp4 if mma_type in ('mxf4xmxf4', 'nvfp4xnvfp4') \
            else _interleave_weights
        l1_w = interleave(l1_weights[0])
        l1_sf = _transpose_sf_for_utccp(interleave(l1_weights[1]))
        l1_transformed = (l1_w, l1_sf)
        # L2: only transpose SF for UTCCP
        l2_transformed = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
    else:
        # BF16: L1 interleave gate/up, L2 unchanged
        l1_transformed = _interleave_weights(l1_weights)
        l2_transformed = l2_weights
    return l1_transformed, l2_transformed


def transform_scales_for_mega_moe(l1_scales: torch.Tensor, l2_scales: torch.Tensor):
    """Convert canonical [gate; up], packed MN-major NVFP4 scales to MegaMoE layout.

    TRT mode uses TRT-packed scales directly.
    """
    return (_transpose_sf_for_utccp(_interleave_weights_packed_fp4(l1_scales)),
            _transpose_sf_for_utccp(l2_scales))


# Weight layout names, and the source names (DeepGEMM, TRT-LLM) that map to them
_WEIGHT_LAYOUTS = {
    'gate_up_block8': 'gate_up_block8', 'megamoe': 'gate_up_block8',
    'row_shuffled': 'row_shuffled', 'trtllm': 'row_shuffled',
    'gate_up_interleaved': 'gate_up_interleaved',
    'up_gate_block16': 'up_gate_block16',
}


def _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights) -> str:
    # Row orders are spelled out on `MegaMoEWeightLayout` (`common/types.cuh`).
    # `gate_up_block8`: `transform_weights_for_mega_moe` output; supports shared experts.
    # `row_shuffled`: TRT-LLM / FlashInfer `shuffle_matrix_a` order, CUTLASS 128x4-atom SFs; NVFP4 or BF16.
    # `gate_up_interleaved`: L1 gate/up rows interleaved per row, unpacked `[E, N, K]` weights,
    # CUTLASS 128x4-atom SFs (`[E][N / 128][K / (4 * gran_k)][128 words]`); NVFP4 or FP8xFP8.
    # `up_gate_block16`: as `gate_up_interleaved`, with L1 rows in 16-row blocks of up then gate
    # (FlashInfer CuTe DSL swap-AB MoE order); NVFP4 or FP8xFP8.
    if weight_layout not in _WEIGHT_LAYOUTS:
        raise ValueError(f'Unsupported MegaMoE weight layout: {weight_layout!r}')
    weight_layout = _WEIGHT_LAYOUTS[weight_layout]
    if weight_layout != 'gate_up_block8' and (shared_l1_weights is not None or shared_l2_weights is not None):
        raise ValueError(f'{weight_layout} weight layout does not support shared experts')
    return weight_layout


def _validate_global_num_tokens(global_num_tokens: Optional[int], num_ranks: int,
                                num_max_tokens_per_rank: int) -> None:
    # Real tokens sent by all EP ranks this call; it only selects the tile, never the result.
    if global_num_tokens is None:
        return
    if not 0 <= global_num_tokens <= num_ranks * num_max_tokens_per_rank:
        raise ValueError(
            f'`global_num_tokens` must be in [0, {num_ranks * num_max_tokens_per_rank}] '
            f'(EP ranks x num_max_tokens_per_rank); got {global_num_tokens}'
        )


@dataclass
class MegaMoECombineEpilogue:
    """Optional post-combine epilogue inputs/outputs for `fp8_fp4_mega_moe` / `nvfp4_mega_moe`.

    Fields:
        rms_weights: 1D contiguous weight tensor of length `H`, 16-byte aligned. Dtype matches `y`
            for BF16/FP32 `y`, and is BF16 when `y` is FP8 (`float8_e4m3fn`).
        rms_eps: positive finite epsilon required when `rms_weights` is provided.
        rms_weight_offset: additive offset applied to `rms_weights` (`w + offset`, default `0.0`).
        residual: optional BF16 `[M, H]` residual added to the combined output (requires BF16 or FP8 `y`,
            non-broadcast, and BF16 combine).
        extra_residual: optional second BF16 `[M, H]` residual added before `residual` (requires `residual`).
        residual_out: optional BF16 `[M, H]` output buffer storing `combined + extra_residual + residual`
            (may alias `residual`; requires `residual`).
        y_sf: required when `y` is `float8_e4m3fn` (MXFP8 1x32 UE8M0 scales packed 4 per `int32`):
            either 4D contiguous `(ceil(M / 128), H // 128, 32, 4)` (128x4 swizzled layout) or
            2D MN-major `(M, H // 128)` with `stride(0) == 1` and `stride(1) >= M`.
    """
    rms_weights: Optional[torch.Tensor] = None
    rms_eps: Optional[float] = None
    rms_weight_offset: float = 0.0
    residual: Optional[torch.Tensor] = None
    extra_residual: Optional[torch.Tensor] = None
    residual_out: Optional[torch.Tensor] = None
    y_sf: Optional[torch.Tensor] = None


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                     shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Optional[Tuple[int, int, int]] = None,
                     recipe_a: Optional[Tuple[int, int]] = None,
                     recipe_b: Optional[Tuple[int, int]] = None,
                     activation: Optional[str] = None,
                     activation_clamp: Optional[float] = None,
                     fast_math: Optional[bool] = None,
                     use_x_scales: bool = False,
                     l1_alphas: Optional[torch.Tensor] = None,
                     l2_alphas: Optional[torch.Tensor] = None,
                     l2_act_scales: Optional[torch.Tensor] = None,
                     weight_layout: str = 'gate_up_block8',
                     global_num_tokens: Optional[int] = None,
                     post_expert_norm: bool = False,
                     post_expert_norm_weight: Optional[torch.Tensor] = None,
                     post_expert_norm_eps: float = 1e-6,
                     post_expert_norm_weight_first: bool = False,
                     broadcast_y: bool = False,
                     rms_weights: Optional[torch.Tensor] = None,
                     rms_eps: Optional[float] = None,
                     combine_epilogue: Optional[MegaMoECombineEpilogue] = None,
                     relu2_scale_mech: Optional[str] = None):
    """Launch MegaMoE with the buffer's activation and activation-specific math by default.

    2D FP32 post-norm gains fuse before transport, with RMS computed from pre-gain values.
    Nonzero products must be normal finite FP32/BF16; FP8 tile scales and reciprocals must also be normal finite,
    and dequantized normalized results BF16-finite after rounding. Zero tiles are valid; ranges are caller-checked.
    """
    buffer_activation = sym_buffer.activation
    if activation is None:
        activation = buffer_activation
    assert activation in _MEGA_MOE_ACTIVATIONS, f'Unsupported activation `{activation}`'
    if activation != buffer_activation and ('powlu_3p5' in (activation, buffer_activation) or
                                            'relu2' in (activation, buffer_activation)):
        raise ValueError(f'MegaMoE activation {activation!r} '
                         f'does not match buffer activation {buffer_activation!r}')
    use_powlu = activation == 'powlu_3p5'
    if fast_math is None:
        fast_math = not use_powlu
    elif use_powlu and fast_math:
        raise ValueError('`powlu_3p5` requires fast_math=False')

    # `broadcast_y`: `y` is `sym_buffer.gathered_y[:num_ranks * num_tokens]`; every rank gets all ranks' rows, rank-major
    # `y` is BF16, FP32, or FP8 E4M3 (MXFP8 with `combine_epilogue.y_sf`); non-BF16 `y` and `residual` cannot be used with
    # `broadcast_y`. `rms_weights` (`y.dtype`, or BF16 for FP8 `y`, with an explicit `rms_eps`) applies an RMSNorm in FP32
    # (over the BF16-rounded combined output without residual, or over the unrounded FP32 residual sum with `residual`).
    weight_layout = _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights)
    if broadcast_y:
        # NOTES: an empty `y` has a null `data_ptr()`, so compare storage and offset
        gathered_y = sym_buffer.gathered_y
        assert gathered_y is not None and y.dtype == gathered_y.dtype and \
            y.untyped_storage().data_ptr() == gathered_y.untyped_storage().data_ptr() and \
            y.storage_offset() == gathered_y.storage_offset(), \
            '`broadcast_y` needs `y` to be a leading slice of `sym_buffer.gathered_y`'
    _validate_global_num_tokens(global_num_tokens, sym_buffer.group.size(), sym_buffer.num_max_tokens_per_rank)
    if activation == 'relu2' and weight_layout != 'gate_up_block8':
        raise ValueError('ReLU2 requires gate_up_block8 weight layout')
    # Non-gated NVFP4 quantizes the L1 output to FP4; `relu2_scale_mech` ('B') must equal the `relu2_row_perm` the weights
    # were transformed with. Every other combination takes no mechanism
    is_relu2_nvfp4 = activation == 'relu2' and sym_buffer.mma_type == 'nvfp4xnvfp4'
    if is_relu2_nvfp4 != (relu2_scale_mech is not None):
        raise ValueError("`relu2_scale_mech` ('B') is required for, and only for, `relu2` with `nvfp4xnvfp4`")
    if relu2_scale_mech is not None and relu2_scale_mech not in _RELU2_SCALE_MECHS:
        raise ValueError(f'`relu2_scale_mech` must be one of {tuple(_RELU2_SCALE_MECHS)}; got {relu2_scale_mech!r}')
    if weight_layout == 'row_shuffled' and sym_buffer.mma_type != 'nvfp4xnvfp4':
        raise ValueError('Row-shuffled (TRT-LLM) weights require NVFP4 MMA')
    if weight_layout in ('gate_up_interleaved', 'up_gate_block16') and sym_buffer.mma_type not in ('nvfp4xnvfp4', 'fp8xfp8'):
        raise ValueError('Gate/up interleaved weights require NVFP4 or FP8xFP8 MMA')
    if post_expert_norm_weight is not None and post_expert_norm_weight.dim() == 2:
        num_experts_per_rank = sym_buffer.num_experts // sym_buffer.group.size()
        if post_expert_norm_weight.shape != (num_experts_per_rank, sym_buffer.hidden) or post_expert_norm_weight_first:
            raise ValueError(
                f'2D per-expert `post_expert_norm_weight` must have shape '
                f'{(num_experts_per_rank, sym_buffer.hidden)} with post_expert_norm_weight_first=False; '
                f'got shape={tuple(post_expert_norm_weight.shape)}, weight_first={post_expert_norm_weight_first}'
            )
    if use_x_scales and sym_buffer.mma_type != 'nvfp4xnvfp4':
        raise ValueError(
            '`use_x_scales` is only supported for `nvfp4xnvfp4`; '
            f'got mma_type={sym_buffer.mma_type!r}'
        )

    if recipe is None and recipe_a is None and recipe_b is None:
        recipe, recipe_a, recipe_b = sym_buffer.recipe, sym_buffer.recipe_a, sym_buffer.recipe_b
    else:
        buffer_gran_k = _recipe_gran_k(sym_buffer.recipe, sym_buffer.recipe_a, sym_buffer.mma_type)
        assert recipe is None or recipe[2] == buffer_gran_k, \
            f'recipe K granularity {recipe[2]} does not match the buffer layout gran_k {buffer_gran_k}'
        assert recipe_a is None or recipe_a[1] == buffer_gran_k, \
            f'recipe_a K granularity {recipe_a[1]} does not match the buffer layout gran_k {buffer_gran_k}'
        assert recipe_b is None or recipe_b[1] == buffer_gran_k, \
            f'recipe_b K granularity {recipe_b[1]} does not match the buffer layout gran_k {buffer_gran_k}'

    if combine_epilogue is not None:
        if rms_weights is not None or rms_eps is not None:
            raise ValueError('Pass `rms_weights`/`rms_eps` either directly or via `combine_epilogue`, not both')
        rms_weights = combine_epilogue.rms_weights
        rms_eps = combine_epilogue.rms_eps
        rms_weight_offset = combine_epilogue.rms_weight_offset
        if rms_weights is None and rms_weight_offset != 0.0:
            raise ValueError('`rms_weight_offset` requires `rms_weights`')
        residual = combine_epilogue.residual
        extra_residual = combine_epilogue.extra_residual
        residual_out = combine_epilogue.residual_out
        y_sf = combine_epilogue.y_sf
    else:
        rms_weight_offset = 0.0
        residual = extra_residual = residual_out = y_sf = None

    (l1_weights_data, l1_weights_sf) = l1_weights
    (l2_weights_data, l2_weights_sf) = l2_weights
    (shared_l1_data, shared_l1_sf) = shared_l1_weights if shared_l1_weights is not None else (None, None)
    (shared_l2_data, shared_l2_sf) = shared_l2_weights if shared_l2_weights is not None else (None, None)
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights_data, l1_weights_sf,
        l2_weights_data, l2_weights_sf,
        shared_l1_data, shared_l1_sf,
        shared_l2_data, shared_l2_sf,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe, recipe_a, recipe_b, sym_buffer.mma_type,
        activation, activation_clamp,
        fast_math, use_x_scales, l1_alphas, l2_alphas, l2_act_scales,
        post_expert_norm, post_expert_norm_weight,
        post_expert_norm_eps, post_expert_norm_weight_first,
        weight_layout, global_num_tokens, broadcast_y,
        rms_weights, rms_eps, rms_weight_offset,
        residual, extra_residual, residual_out, y_sf,
        _RELU2_SCALE_MECHS.get(relu2_scale_mech, 0)
    )

def nvfp4_mega_moe(y: torch.Tensor,
                   l1_weights: Tuple[torch.Tensor, torch.Tensor],
                   l2_weights: Tuple[torch.Tensor, torch.Tensor],
                   sym_buffer: SymmBuffer,
                   shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                   shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                   cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                   activation: str = 'swiglu',
                   activation_clamp: Optional[float] = None,
                   fast_math: bool = True,
                   use_x_scales: bool = False,
                   l1_alphas: Optional[torch.Tensor] = None,
                   l2_alphas: Optional[torch.Tensor] = None,
                   l2_act_scales: Optional[torch.Tensor] = None,
                   weight_layout: str = 'gate_up_block8',
                   global_num_tokens: Optional[int] = None,
                   post_expert_norm: bool = False,
                   post_expert_norm_weight: Optional[torch.Tensor] = None,
                   post_expert_norm_eps: float = 1e-6,
                   post_expert_norm_weight_first: bool = False,
                   rms_weights: Optional[torch.Tensor] = None,
                   rms_eps: Optional[float] = None,
                   combine_epilogue: Optional[MegaMoECombineEpilogue] = None,
                   relu2_scale_mech: Optional[str] = None):
    fp8_fp4_mega_moe(
        y, l1_weights, l2_weights, sym_buffer,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        recipe=(1, 1, 16),
        activation=activation, activation_clamp=activation_clamp,
        fast_math=fast_math, use_x_scales=use_x_scales,
        l1_alphas=l1_alphas, l2_alphas=l2_alphas, l2_act_scales=l2_act_scales,
        post_expert_norm=post_expert_norm,
        post_expert_norm_weight=post_expert_norm_weight,
        post_expert_norm_eps=post_expert_norm_eps,
        post_expert_norm_weight_first=post_expert_norm_weight_first,
        weight_layout=weight_layout, global_num_tokens=global_num_tokens,
        rms_weights=rms_weights, rms_eps=rms_eps,
        combine_epilogue=combine_epilogue,
        relu2_scale_mech=relu2_scale_mech
    )


def bf16_mega_moe(y: torch.Tensor,
                  l1_weights: torch.Tensor,
                  l2_weights: torch.Tensor,
                  sym_buffer: SymmBuffer,
                  shared_l1_weights: Optional[torch.Tensor] = None,
                  shared_l2_weights: Optional[torch.Tensor] = None,
                  cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                  activation: str = 'swiglu',
                  activation_clamp: Optional[float] = None,
                  fast_math: bool = True,
                  weight_layout: str = 'gate_up_block8',
                  global_num_tokens: Optional[int] = None,
                  post_expert_norm: bool = False,
                  post_expert_norm_weight: Optional[torch.Tensor] = None,
                  post_expert_norm_eps: float = 1e-6,
                  post_expert_norm_weight_first: bool = False):
    weight_layout = _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights)
    if weight_layout in ('gate_up_interleaved', 'up_gate_block16'):
        raise ValueError('Gate/up interleaved weights require NVFP4 or FP8xFP8 MMA')
    _validate_global_num_tokens(global_num_tokens, sym_buffer.group.size(), sym_buffer.num_max_tokens_per_rank)
    _C.bf16_mega_moe(
        y,
        l1_weights,
        l2_weights,
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts,
        sym_buffer.num_topk,
        activation, activation_clamp,
        fast_math, post_expert_norm, post_expert_norm_weight,
        post_expert_norm_eps, post_expert_norm_weight_first,
        weight_layout, global_num_tokens
    )


def get_block_m_for_mega_moe(num_ranks: int, num_experts: int,
                             num_max_tokens_per_rank: int, num_tokens: int,
                             num_topk: int, mma_type: str = 'fp8xfp4',
                             global_num_tokens: Optional[int] = None) -> int:
    """`BLOCK_M` the kernel will pick with shared experts — callers need it to lay out shared-expert SFs.

    Pass the same `global_num_tokens` as the kernel call, or the two selections can differ. Without shared experts the
    kernel may pick a larger tile (NVFP4 on SM103/SM107 with `intermediate_hidden >= 4096`), which no layout depends on.
    """
    _validate_global_num_tokens(global_num_tokens, num_ranks, num_max_tokens_per_rank)
    return int(_C.get_block_m_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type, global_num_tokens))


def mega_moe_pre_dispatch(x: torch.Tensor,
                          topk_idx: torch.Tensor,
                          topk_weights: torch.Tensor,
                          buf_x: torch.Tensor,
                          buf_x_sf: torch.Tensor,
                          buf_topk_idx: torch.Tensor,
                          buf_topk_weights: torch.Tensor,
                          num_tokens: int,
                          group_size: int = 32,
                          mma_type: str = 'fp8xfp4',
                          buf_x_scales: Optional[torch.Tensor] = None,
                          expert_scales: Optional[torch.Tensor] = None) -> None:
    _C.mega_moe_pre_dispatch(
        x, topk_idx, topk_weights,
        buf_x, buf_x_sf, buf_topk_idx, buf_topk_weights,
        num_tokens, group_size, mma_type,
        buf_x_scales, expert_scales,
    )


def mega_moe_pre_dispatch_sm90(x: torch.Tensor,
                               topk_idx: torch.Tensor,
                               topk_weights: torch.Tensor,
                               buf_x: torch.Tensor,
                               buf_x_sf: torch.Tensor,
                               buf_topk_idx: torch.Tensor,
                               buf_topk_weights: torch.Tensor,
                               num_tokens: int,
                               group_size: int = 128,
                               routed_scaling_factor: float = 1.0) -> None:
    _C.mega_moe_pre_dispatch_sm90(
        x, topk_idx, topk_weights,
        buf_x, buf_x_sf, buf_topk_idx, buf_topk_weights,
        num_tokens, group_size, float(routed_scaling_factor),
    )
