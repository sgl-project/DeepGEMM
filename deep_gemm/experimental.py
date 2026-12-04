"""Experimental kernels without stability guarantees."""
from . import _C

bf16_gemm_nt_with_swiglu_n5632_k1024 = _C.bf16_gemm_nt_with_swiglu_n5632_k1024
bf16_gemm_nt_with_add_norm_n1024_k2816 = _C.bf16_gemm_nt_with_add_norm_n1024_k2816
bf16_gemm_nt_with_bias_add_norm_n1024_k1024 = _C.bf16_gemm_nt_with_bias_add_norm_n1024_k1024
batched_bf16_newton_schulz = _C.batched_bf16_newton_schulz


def fp8_gemm_nt_segmented_k256(a, b, d):
    _C.fp8_gemm_nt_segmented_k256(*a, *b, d)


def v41f_qkv_lora(x, qkv_weight, q_b_weight, q_norm_weight, kv_norm_weight,
                  positions, cos_sin, slots, q, cache, eps):
    _C.v41f_qkv_lora(*x, *qkv_weight, *q_b_weight, q_norm_weight, kv_norm_weight,
                     positions, cos_sin, slots, q, cache, eps)


def v41f_wv_o_proj(x, wv_weight, o_weight, y):
    _C.v41f_wv_o_proj(*x, *wv_weight, *o_weight, y)
