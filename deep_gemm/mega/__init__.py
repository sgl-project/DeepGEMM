import os
import torch
import types
import warnings
from typing import Tuple, Optional, Union
from ..utils.math import align

# noinspection PyBroadException
try:
    # noinspection PyProtectedMember
    import torch.distributed._symmetric_memory as symm_mem
    import torch.distributed as dist
except Exception as exception:
    print(f'Failed to load mega kernels, please check your PyTorch version: {exception}')

from .. import _C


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


# `layout::kCandidateBlockM`
_CANDIDATE_BLOCK_MS = (8, 16, 32, 64, 96, 128, 192, 240)
# Packed top-k words: bits 16-29 hold the expert id, bit 30 selects the FP32 weight of `topk_weights`
_NUM_PACKED_EXPERT_IDS = 1 << 14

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
                 gather_output: bool = False,
                 exact_num_max_tokens: bool = False,
                 max_block_m: Optional[int] = None):
        # `exact_num_max_tokens`: keep the row count as given; `max_block_m`: largest M tile the rings are sized for
        if exact_num_max_tokens:
            if num_max_tokens_per_rank <= 0 or num_max_tokens_per_rank % 128 != 0:
                raise ValueError('`exact_num_max_tokens` needs a positive multiple of 128 rows')
        else:
            num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())
        if (exact_num_max_tokens or max_block_m) and mma_type == 'bf16xbf16':
            raise ValueError('`exact_num_max_tokens` and `max_block_m` are not supported by the BF16 kernel')
        if max_block_m and max_block_m not in _CANDIDATE_BLOCK_MS:
            raise ValueError(f'`max_block_m` must be one of {_CANDIDATE_BLOCK_MS}; got {max_block_m}')
        self.max_block_m = int(max_block_m or 0)
        assert activation in ('swiglu', 'swigluoai', 'situ'), f'Unsupported activation `{activation}`'
        assert activation != 'situ' or mma_type in ('fp8xfp4', 'fp8xfp8', 'nvfp4xnvfp4'), \
            '`situ` activation is supported only for `fp8xfp4`, `fp8xfp8` and `nvfp4xnvfp4` MegaMoE'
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
                       num_shared_experts, recipe, recipe_a, recipe_b, self.max_block_m)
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


def transform_weights_for_mega_moe(
    l1_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    l2_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    activation: str = 'swiglu',
    mma_type: str = 'fp8xfp4'
) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
           Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    assert activation in ('swiglu', 'swigluoai', 'situ'), f'Unsupported activation `{activation}`'
    assert activation != 'situ' or (
        isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple)
    ), '`situ` activation needs quantized (weight, sf) MegaMoE weights'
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


def _uses_sm107_packed_k64(l1_weights: torch.Tensor) -> bool:
    # Mirrors the C++ choice of `MegaMoEMainloop::SM107PackedK64`: CC 10.7, packed FP4 (int8) weights, not disabled
    return (torch.cuda.get_device_capability(l1_weights.device) == (10, 7) and l1_weights.dtype == torch.int8 and
            int(os.environ.get('DG_MEGA_MOE_SM107_K64', '1')) != 0)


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
                     broadcast_y: bool = False,
                     numerics: str = 'default',
                     split4_combine_max_tokens: int = 0,
                     topk_format: str = 'int64',
                     topk_first_expert: int = 0):
    """Fused FP8 x FP4 (or FP4 x FP4) MoE over the group's experts.

    Input contract: a token's top-k expert ids are distinct (ignoring padded `-1` slots). One-rank groups count
    and look up tokens per expert from the ids directly, so a repeated id in one token leaves a slot's
    combine row unwritten.

    `numerics='trtllm'`: rounding placement of FlashInfer's trtllm-gen MoE (needs `fast_math=True`); the split-4
    combine is not batch-invariant.
    `topk_format='packed'`: int32 words `(expert id << 16) | bf16(weight)`, ids counted from `topk_first_expert`
    (bits 16-29: the id, below 16384; bit 30 set: take the FP32 weight from `sym_buffer.topk_weights` instead;
    a negative word is an empty slot).
    `broadcast_y`: `y` is `sym_buffer.gathered_y[:num_ranks * num_tokens]`; every rank gets all ranks' rows, rank-major.
    """
    weight_layout = _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights)
    if broadcast_y:
        # NOTES: an empty `y` has a null `data_ptr()`, so compare storage and offset
        gathered_y = sym_buffer.gathered_y
        assert gathered_y is not None and y.dtype == gathered_y.dtype and \
            y.untyped_storage().data_ptr() == gathered_y.untyped_storage().data_ptr() and \
            y.storage_offset() == gathered_y.storage_offset(), \
            '`broadcast_y` needs `y` to be a leading slice of `sym_buffer.gathered_y`'
    _validate_global_num_tokens(global_num_tokens, sym_buffer.group.size(), sym_buffer.num_max_tokens_per_rank)
    if numerics not in ('default', 'trtllm'):
        raise ValueError(f"`numerics` must be 'default' or 'trtllm'; got {numerics!r}")
    if numerics == 'trtllm' and (sym_buffer.mma_type != 'fp8xfp4' or activation != 'situ'):
        raise ValueError("`numerics='trtllm'` is only supported for `fp8xfp4` with `activation='situ'`")
    if topk_format not in ('int64', 'packed'):
        raise ValueError(f"`topk_format` must be 'int64' or 'packed'; got {topk_format!r}")
    if topk_format == 'packed' and (sym_buffer.group.size() != 1 or sym_buffer.mma_type != 'fp8xfp4'
                                    or shared_l1_weights is not None or post_expert_norm):
        raise ValueError("`topk_format='packed'` is only supported for one-rank `fp8xfp4` groups of routed experts")
    if topk_first_expert != 0 and topk_format != 'packed':
        raise ValueError("`topk_first_expert` requires `topk_format='packed'`")
    if not 0 <= topk_first_expert < _NUM_PACKED_EXPERT_IDS:
        raise ValueError(f'`topk_first_expert` must be in [0, {_NUM_PACKED_EXPERT_IDS}); got {topk_first_expert}')
    if topk_format == 'packed' and topk_first_expert + sym_buffer.num_experts > _NUM_PACKED_EXPERT_IDS:
        raise ValueError(f'packed expert ids must stay below {_NUM_PACKED_EXPERT_IDS}: `topk_first_expert` '
                         f'{topk_first_expert} + {sym_buffer.num_experts} experts')
    if split4_combine_max_tokens != 0 and numerics != 'trtllm':
        raise ValueError("`split4_combine_max_tokens` requires `numerics='trtllm'`")
    if weight_layout == 'row_shuffled' and sym_buffer.mma_type != 'nvfp4xnvfp4' and not (
            sym_buffer.mma_type == 'fp8xfp4' and activation == 'situ'):
        raise ValueError('Row-shuffled (TRT-LLM) weights require NVFP4 MMA, or FP8xFP4 with the SiTU activation')
    if weight_layout == 'row_shuffled' and sym_buffer.mma_type == 'fp8xfp4' and not _uses_sm107_packed_k64(l1_weights[0]):
        raise ValueError('Row-shuffled FP8xFP4 weights need the SM107 packed K=64 MMA '
                         '(CC 10.7, packed FP4 weights, `DG_MEGA_MOE_SM107_K64` not 0)')
    if weight_layout in ('gate_up_interleaved', 'up_gate_block16') and sym_buffer.mma_type not in ('nvfp4xnvfp4', 'fp8xfp8'):
        raise ValueError('Gate/up interleaved weights require NVFP4 or FP8xFP8 MMA')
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

    if numerics == 'trtllm':
        # Validated against trtllm-gen for routed experts, the fast SiTU and the local BF16 combine only
        if not fast_math:
            raise ValueError("`numerics='trtllm'` needs `fast_math=True` (trtllm-gen's fast tanh and reciprocal)")
        if shared_l1_weights is not None or post_expert_norm or broadcast_y:
            raise ValueError("`numerics='trtllm'` does not support shared experts, `post_expert_norm` or `broadcast_y`")
        if _recipe_gran_k(recipe, recipe_a, sym_buffer.mma_type) == 128:
            raise ValueError("`numerics='trtllm'` does not support blockwise-128 FP8 SFs")
        if int(os.environ.get('DG_USE_FP8_COMBINE', '0')) != 0:
            raise ValueError("`numerics='trtllm'` does not support `DG_USE_FP8_COMBINE`")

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
        numerics == 'trtllm', split4_combine_max_tokens,
        topk_format == 'packed', topk_first_expert,
        sym_buffer.max_block_m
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
                   post_expert_norm_weight_first: bool = False):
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
        weight_layout=weight_layout, global_num_tokens=global_num_tokens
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
    """`BLOCK_M` the kernel will pick — callers need it to lay out shared-expert SFs.

    Pass the same `global_num_tokens` as the kernel call, or the two selections can differ.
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
