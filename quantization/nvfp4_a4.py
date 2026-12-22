#!/usr/bin/env python3
"""Real NVFP4 W4A4 linear for GB10/sm_121.

Uses torch.nn.functional.scaled_mm with BlockWise1x16 + SWIZZLE_32_4_4.
Weights are packed once with torchao; activations use the fused Triton
quantizer from spark-nvfp4-bench when available.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

from torchao.prototype.mx_formats.nvfp4_tensor import (
    NVFP4Tensor,
    per_tensor_amax_to_scale,
)
from torchao.prototype.mx_formats.utils import (
    hp_data_dims_to_swizzled_scale_dims_nvfp4,
    to_blocked,
)

_FAST = None
_FLASH = None
try:
    from flashinfer import nvfp4_quantize as _flash_quant, SfLayout as _SfLayout
    _FLASH = _flash_quant
except Exception:
    _FLASH = None

try:
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    from nvfp4_quant_triton import nvfp4_quantize as _fast_quant  # type: ignore
    _FAST = _fast_quant
except Exception:
    _FAST = None



def hadamard_block(block: int, device=None, dtype=torch.float32):
    """Normalized Sylvester Hadamard matrix, block must be a power of two."""
    if block & (block - 1):
        raise ValueError("block must be a power of two")
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < block:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0
        )
    return h / (block ** 0.5)


def feature_rotate(x, h, block):
    shape = x.shape
    b = shape[-1] // block
    y = x.reshape(-1, b, block).float() @ h.to(x.device)
    return y.to(x.dtype).reshape(shape)


def weight_rotate(w, h, block):
    b = w.shape[1] // block
    y = w.reshape(w.shape[0], b, block).float() @ h.to(w.device)
    return y.to(w.dtype).reshape(w.shape)

def pack_weight(w: torch.Tensor):
    w = w.detach().to(torch.bfloat16).contiguous()
    pts = per_tensor_amax_to_scale(w.abs().amax()).clamp_min(1e-12)
    q = NVFP4Tensor.to_nvfp4(
        w, 16, per_tensor_scale=pts, is_swizzled_scales=True
    )
    return q.qdata.view(torch.float4_e2m1fn_x2), q.scale, q.per_tensor_scale


def pack_activation(x: torch.Tensor):
    x = x.contiguous()
    M, K = x.shape
    pts = per_tensor_amax_to_scale(x.abs().amax()).clamp_min(1e-12)
    if _FLASH is not None and os.getenv("BOLTZ_FAST_A4", "1") == "1":
        try:
            # flashinfer expects the inverse global scale (multiplier), not
            # the quantization scale itself.  linear layout + to_blocked is
            # byte-identical to torchao's swizzled scales.
            q, sf = _FLASH(
                x,
                torch.tensor([float(1.0 / pts)], device=x.device, dtype=torch.float32),
                sfLayout=_SfLayout.layout_128x4,
                do_shuffle=False,
                sf_vec_size=16,
            )
            scale_M, scale_K = hp_data_dims_to_swizzled_scale_dims_nvfp4(M, K)
            s = sf.view(torch.float8_e4m3fn).view(scale_M, scale_K)
            return q.view(torch.float4_e2m1fn_x2), s, pts
        except Exception:
            pass
    if _FAST is not None and os.getenv("BOLTZ_FAST_A4") == "1":
        q, s = _FAST(x, pts)
        scale_M, scale_K = hp_data_dims_to_swizzled_scale_dims_nvfp4(M, K)
        s = to_blocked(s).view(scale_M, scale_K)
        return q.view(torch.float4_e2m1fn_x2), s, pts
    q = NVFP4Tensor.to_nvfp4(x, 16, per_tensor_scale=pts, is_swizzled_scales=True)
    return q.qdata.view(torch.float4_e2m1fn_x2), q.scale, q.per_tensor_scale


def dequant_weight(wq, ws, wp):
    q = wq.view(torch.uint8)
    t = NVFP4Tensor(q, ws, 16, torch.bfloat16, wp, None, True, False, None)
    return t.dequantize(torch.float32)


def nvfp4_w4a16_linear(x, wq, ws, wp, bias=None):
    """FP4-packed weights with BF16 activations (selective-activation path)."""
    w = dequant_weight(wq, ws, wp).to(x.dtype)
    return F.linear(x, w, bias)


def nvfp4_a4_linear(x, wq, ws, wp, bias=None):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).to(torch.bfloat16)
    xq, xs, xp = pack_activation(x2)
    out = scaled_mm(
        xq, wq.t(),
        xs, ScalingType.BlockWise1x16,
        ws, ScalingType.BlockWise1x16,
        SwizzleType.SWIZZLE_32_4_4, SwizzleType.SWIZZLE_32_4_4,
        bias=None, output_dtype=torch.bfloat16,
    )
    out.mul_((xp * wp).to(torch.bfloat16))
    if bias is not None:
        out.add_(bias)
    return out.reshape(*shape[:-1], out.shape[-1]).to(x.dtype)
