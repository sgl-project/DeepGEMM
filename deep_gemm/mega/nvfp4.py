"""Load-time NVFP4 weight preparation for SM90 FP8/FP4 MegaMoE.

Weights retain packed E2M1 values and nonnegative E4M3 scales per 16 K
elements. SM90 decodes them to FP8 operands; it has no native FP4 MMA.
Execution uses ``round_E4M3(q * scale / 8) * (8 * global_scale)`` and can
introduce additional rounding or small-scale underflow.
"""

from typing import Optional, Tuple

import torch

from .mxfp4 import (
    _interleave_mxfp4_rows,
    _reorder_mxfp4_sign_bits_for_sm90,
    _require,
    _tile_mxfp4_weights_for_sm90,
)


NVFP4CheckpointWeights = Tuple[torch.Tensor, torch.Tensor]
NVFP4ProcessedWeights = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_SM90_NVFP4_MAX_GLOBAL_SCALE = torch.finfo(torch.float32).max / 8


def _normalize_nvfp4_scales(sf: torch.Tensor) -> torch.Tensor:
    if not isinstance(sf, torch.Tensor):
        raise TypeError('NVFP4 scale must be a torch.Tensor')
    if sf.dtype == torch.float32:
        _require(bool((torch.isfinite(sf) & (sf >= 0)).all().item()), 'NVFP4 scales must be finite and nonnegative')
        encoded = sf.to(torch.float8_e4m3fn)
        _require(bool((encoded.float() == sf).all().item()), 'FP32 NVFP4 scales must be exactly representable in E4M3')
        sf = encoded
    if sf.dtype == torch.float8_e4m3fn:
        sf = sf.contiguous().view(torch.uint8)
    elif sf.dtype != torch.uint8:
        raise TypeError('NVFP4 scale must have dtype uint8, float8_e4m3fn, or float32')
    sf = sf.contiguous()
    _validate_scale_bytes(sf)
    return sf


def _validate_scale_bytes(scales: torch.Tensor) -> None:
    _require((scales <= 126).all().item(), 'NVFP4 scale bytes must encode finite nonnegative E4M3 values')


def _validate_nvfp4_layer_pair(w1: torch.Tensor, w2: torch.Tensor) -> None:
    _require(
        w1.device == w2.device and w1.size(0) == w2.size(0),
        'L1 and L2 NVFP4 weights must share a device and expert count',
    )
    _require(
        w1.size(1) == w2.size(2) * 4 and w2.size(1) == w1.size(2) * 2,
        'incompatible NVFP4 L1/L2 shapes: expected [E, 2I, H/2] and [E, H, I/2]',
    )
    hidden, intermediate = w2.size(1), w1.size(1) // 2
    _require(
        hidden <= 8192 and hidden % 512 == 0 and 512 <= intermediate <= 4096 and intermediate % 256 == 0,
        'SM90 NVFP4 MegaMoE requires hidden % 512 == 0, hidden <= 8192, '
        '512 <= intermediate <= 4096, and intermediate % 256 == 0',
    )


def _normalize_nvfp4_global_scale(scale: Optional[torch.Tensor], weight: torch.Tensor, gate_up: bool) -> torch.Tensor:
    experts = weight.size(0)
    shape = (experts, 2) if gate_up else (experts,)
    if scale is None:
        return torch.ones(shape, dtype=torch.float32, device=weight.device)
    if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
        raise TypeError('NVFP4 global scales must be FP32 tensors')
    _require(scale.device == weight.device, 'NVFP4 global scales must be on the weight device')
    if gate_up and scale.shape == (experts,):
        scale = scale[:, None].expand(experts, 2)
    _require(tuple(scale.shape) == shape, f'NVFP4 global scales must have shape {shape}')
    _validate_global_scale(scale)
    return scale.contiguous()


def _validate_global_scale(scale: torch.Tensor) -> None:
    valid = (scale > 0) & (scale <= _SM90_NVFP4_MAX_GLOBAL_SCALE)
    _require(
        valid.all().item(),
        'NVFP4 global scales must be finite and positive, with 8 * global_scale representable in FP32',
    )


def _normalize_nvfp4_weights(weights: NVFP4CheckpointWeights, name: str) -> NVFP4CheckpointWeights:
    if not isinstance(weights, tuple) or len(weights) != 2:
        raise TypeError(f'{name} must be a (packed_weight, e4m3_scale) tuple')
    weight, sf = weights
    if not isinstance(weight, torch.Tensor) or weight.dtype not in (torch.uint8, torch.int8):
        raise TypeError(f'{name} packed weight must have dtype uint8 or int8')
    sf = _normalize_nvfp4_scales(sf)
    weight = weight.contiguous().view(torch.int8)
    _require(
        weight.dim() == 3 and sf.dim() == 3 and all(d > 0 for d in weight.shape),
        f'{name} requires nonempty [E, N, K/2] weights and [E, N, K/16] scales',
    )
    _require(
        weight.device == sf.device and weight.shape[:2] == sf.shape[:2] and weight.size(2) == sf.size(2) * 8,
        f'{name} weights and scales must share [E, N], device, and logical K',
    )
    return weight, sf


def _transpose_nvfp4_scales_for_sm90(sf: torch.Tensor) -> torch.Tensor:
    experts, rows, groups = sf.shape
    return sf.reshape(experts, rows, groups // 8, 8).permute(0, 2, 1, 3).contiguous().view(sf.shape)


def _permute_k64(tensor: torch.Tensor, dim: int, packed: bool = False) -> torch.Tensor:
    """Transpose the two 4-way groups within each 64-channel block."""
    width = 2 if packed else 4  # Two E2M1 values per byte in packed columns.
    blocks = tensor.unflatten(dim, (-1, 4, 4, width))
    return blocks.transpose(dim + 1, dim + 2).contiguous().view_as(tensor)


def transform_weights_for_fp8_nvfp4_mega_moe_sm90(
    l1_weights: NVFP4CheckpointWeights,
    l2_weights: NVFP4CheckpointWeights,
    l1_weight_scale_2: Optional[torch.Tensor] = None,
    l2_weight_scale_2: Optional[torch.Tensor] = None,
    *,
    kperm64: bool = False,
) -> Tuple[NVFP4ProcessedWeights, NVFP4ProcessedWeights]:
    """Prepare tiled NVFP4 triples ``(packed_e2m1, e4m3_scale, global_scale)``.

    Checkpoint weights are canonical ``[E, 2I, H/2]`` (gate then up) and
    ``[E, H, I/2]``, with scales ``[E, N, K/16]``. Scale bytes are E4M3
    encodings, not MXFP4 UE8M0 exponents. Zero group scales are valid.
    H is a positive multiple of 512, up to 8192; I is a multiple of 256
    between 512 and 4096, inclusive.

    Global scales are FP32 dequantization multipliers. L1 accepts ``[E, 2]``
    with independent gate/up scales, or ``[E]`` shared by both; L2 is ``[E]``.
    Omitted globals default to one. No activation scales are incorporated.

    Packed output uses ``[E, N/256, K/128, 16384]``. The scale retains logical
    ``[E, N, K/16]`` shape with opaque physical ``[E, K/128, N, 8]`` order.
    With kperm64=True, pass the same flag to pre-dispatch. Scale tensors
    expose their physical 4-D shape to identify the K64 layout. FC1 output
    channels are permuted offline, so the FC2 input needs no extra kernel.
    This load-time conversion preserves weight codes and may synchronize CUDA
    to validate scales; inference wrappers only inspect tensor metadata.
    """
    l1 = _normalize_nvfp4_weights(l1_weights, 'L1 NVFP4')
    l2 = _normalize_nvfp4_weights(l2_weights, 'L2 NVFP4')
    _validate_nvfp4_layer_pair(l1[0], l2[0])
    result = []
    for (weight, sf), scale, gate_up in ((l1, l1_weight_scale_2, True), (l2, l2_weight_scale_2, False)):
        global_scale = _normalize_nvfp4_global_scale(scale, weight, gate_up)
        if kperm64:
            weight = _permute_k64(weight, dim=2, packed=True)
            if gate_up:
                weight = _permute_k64(weight, dim=1)
                sf = _permute_k64(sf, dim=1)
        if gate_up:
            weight, sf = _interleave_mxfp4_rows(weight), _interleave_mxfp4_rows(sf)
        weight = _tile_mxfp4_weights_for_sm90(_reorder_mxfp4_sign_bits_for_sm90(weight))
        sf = _transpose_nvfp4_scales_for_sm90(sf)
        if kperm64:
            experts, rows, groups = sf.shape
            sf = sf.view(experts, groups // 8, rows, 8)
        result.append((weight, sf, global_scale))
    # Values were checked before packing. Avoid a second device synchronization.
    _validate_processed_nvfp4_kernel_weights(*result)
    return result[0], result[1]


def _validate_processed_nvfp4_kernel_weights(
    l1_weights: NVFP4ProcessedWeights, l2_weights: NVFP4ProcessedWeights
) -> None:
    """Check prepared metadata without reading values or synchronizing CUDA."""
    logical = []
    for index, weights in enumerate((l1_weights, l2_weights)):
        if not isinstance(weights, tuple) or len(weights) != 3:
            raise TypeError('NVFP4 weights must be processed triples; transform checkpoint weights first')
        weight, sf, global_scale = weights
        if not all(isinstance(t, torch.Tensor) for t in weights):
            raise TypeError('NVFP4 processed entries must be torch.Tensor objects')
        _require(
            weight.ndim == 4 and weight.shape[-1] == 16384 and all(d > 0 for d in weight.shape),
            'NVFP4 tiled weights must be nonempty [E, N/256, K/128, 16384] tensors',
        )
        if weight.dtype != torch.int8 or sf.dtype != torch.uint8 or global_scale.dtype != torch.float32:
            raise TypeError('NVFP4 processed triples require int8 weights, uint8 scales, and FP32 globals')
        experts, n_blocks, k_blocks, _ = weight.shape
        if sf.ndim == 4:
            _require(
                tuple(sf.shape) == (experts, k_blocks, n_blocks * 256, 8),
                'K64 scales must have shape [E, K/128, N, 8]',
            )
        else:
            _require(
                tuple(sf.shape) == (experts, n_blocks * 256, k_blocks * 8),
                'NVFP4 scale must have logical shape [E, N, K/16]',
            )
        _require(
            tuple(global_scale.shape) == ((experts, 2) if index == 0 else (experts,)),
            'NVFP4 global scales must be [E, 2] for L1 and [E] for L2',
        )
        _require(all(t.is_contiguous() for t in weights), 'NVFP4 processed tensors must be contiguous')
        _require(weight.device == sf.device == global_scale.device, 'NVFP4 processed tensors must share a device')
        logical.append(weight.view(experts, n_blocks * 256, k_blocks * 64))
    _require(l1_weights[1].ndim == l2_weights[1].ndim, 'NVFP4 K layouts must match')
    _validate_nvfp4_layer_pair(*logical)


def validate_nvfp4_mega_moe_weights(l1_weights: NVFP4ProcessedWeights, l2_weights: NVFP4ProcessedWeights) -> None:
    """Check prepared tensor alignment and scale values before inference or Graph capture.

    The transform validates the inputs before packing. Call this after assembling
    processed triples manually, then keep their contents immutable.
    """
    _validate_processed_nvfp4_kernel_weights(l1_weights, l2_weights)
    for weight, sf, global_scale in (l1_weights, l2_weights):
        _require(
            weight.data_ptr() % 16 == 0 and sf.data_ptr() % 16 == 0,
            'NVFP4 packed weights and group scales require 16-byte alignment',
        )
        _validate_scale_bytes(sf)
        _validate_global_scale(global_scale)
