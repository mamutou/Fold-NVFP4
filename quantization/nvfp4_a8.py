#!/usr/bin/env python3
"""Software W4A8: NVFP4-stored weights, FP8 compute.

Native mixed FP4/FP8 tensor cores are not exposed by torch._scaled_mm or
flashinfer; this path dequantizes the FP4 weight to FP8 per forward and uses
the real FP8 tensor-core GEMM.  It is an emulation, not a native W4A8 MMA.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.functional import ScalingType, scaled_mm

from .nvfp4_a4 import dequant_weight, pack_weight


def nvfp4_a8_linear(x, wq, ws, wp, bias=None):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).float()
    w = dequant_weight(wq, ws, wp).to(torch.float32)
    sw = (w.abs().amax() / 448.0).clamp_min(1e-12).reshape(())
    w8 = (w / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    sa = (x2.abs().amax() / 448.0).clamp_min(1e-12).reshape(())
    x8 = (x2 / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = scaled_mm(
        x8, w8.t(), sa, ScalingType.TensorWise,
        sw, ScalingType.TensorWise, output_dtype=torch.bfloat16,
    )
    if bias is not None:
        out.add_(bias)
    return out.reshape(*shape[:-1], out.shape[-1]).to(x.dtype)
