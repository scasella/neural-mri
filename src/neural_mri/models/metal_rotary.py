"""Fused Qwen rotary arithmetic for an unpadded, single-item cached decode."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
import torch


@lru_cache(maxsize=1)
def rotary_kernel():
    return torch.mps.compile_shader("""
    #include <metal_stdlib>
    using namespace metal;
    kernel void rotate_pair(device const bfloat *q, device const bfloat *k,
        device const bfloat *c, device const bfloat *s, device bfloat *qo,
        device bfloat *ko, constant uint &width, constant uint &nq,
        constant uint &hq, constant uint &hk, uint i [[thread_position_in_grid]]) {
        bool query = i < nq;
        uint j = query ? i : i - nq;
        uint d = j % width, halfdim = width / 2;
        uint alt = d < halfdim ? j+halfdim : j-halfdim;
        uint trig = (j / width / (query ? hq : hk))*width + d;
        bfloat x = query ? q[j] : k[j];
        bfloat y = query ? q[alt] : k[alt];
        // Match the original three BF16 operations including intermediate rounding.
        bfloat a = bfloat(float(x)*float(c[trig]));
        bfloat b = bfloat((d < halfdim ? -float(y) : float(y))*float(s[trig]));
        bfloat out = bfloat(float(a)+float(b));
        if (query) qo[j]=out; else ko[j]=out;
    }
    """).rotate_pair


@contextmanager
def single_item_rotary(enabled):
    if not enabled:
        yield
        return
    import transformers.models.qwen3.modeling_qwen3 as qwen

    original = qwen.apply_rotary_pos_emb
    kernel = rotary_kernel()

    def rotate(q, k, cos, sin, *args, **kwargs):
        qt, kt = q.transpose(1, 2), k.transpose(1, 2)
        if q.shape[0] != 1 or not qt.is_contiguous() or not kt.is_contiguous():
            return original(q, k, cos, sin, *args, **kwargs)
        qo, ko = torch.empty_like(qt), torch.empty_like(kt)
        kernel(
            qt,
            kt,
            cos,
            sin,
            qo,
            ko,
            q.shape[-1],
            q.numel(),
            q.shape[1],
            k.shape[1],
            threads=q.numel() + k.numel(),
        )
        return qo.transpose(1, 2), ko.transpose(1, 2)

    norm_tail = normalize_kernel()
    native_norm = qwen.Qwen3RMSNorm.forward

    def norm(module, x):
        if not x.is_contiguous() or x.dtype != torch.bfloat16:
            return native_norm(module, x)
        # Let the original backend perform the floating-point reduction.
        variance = x.float().pow(2).mean(-1, keepdim=True)
        out = torch.empty_like(x)
        norm_tail(
            x,
            variance,
            module.weight,
            out,
            x.shape[-1],
            float(module.variance_epsilon),
            threads=x.numel(),
        )
        return out

    with (
        patch.object(qwen, "apply_rotary_pos_emb", rotate),
        patch.object(qwen.Qwen3RMSNorm, "forward", norm),
    ):
        yield


@lru_cache(maxsize=1)
def normalize_kernel():
    return torch.mps.compile_shader("""
    #include <metal_stdlib>
    using namespace metal;
    kernel void norm_tail(device const bfloat *x, device const float *mean_square,
        device const bfloat *weight, device bfloat *out, constant uint &width,
        constant float &eps, uint i [[thread_position_in_grid]]) {
        bfloat normalized = bfloat(float(x[i]) * rsqrt(mean_square[i/width]+eps));
        out[i]=bfloat(float(normalized)*float(weight[i%width]));
    }
    """).norm_tail
