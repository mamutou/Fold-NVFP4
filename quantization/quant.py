"""Weight-only quantization for Boltz-2 (research reference implementation).

Formats
-------
nvfp4 : NVIDIA FP4 (E2M1 elements, block size 16, FP8 E4M3 block scale,
        FP32 per-tensor global scale).  Weights only; activations stay in the
        model's native dtype (bf16 under bf16-mixed autocast).
fp8   : E4M3 per-output-channel weight-only.
int8  : symmetric per-output-channel weight-only.

The point of this module is numerical fidelity, not speed: the dequantized
weight is cached once per (device, dtype) and used in an ordinary F.linear.
That is exactly the arithmetic a weight-only kernel performs (dequant -> GEMM),
so accuracy conclusions are hardware-independent.
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F
from torch import nn

# E2M1 representable magnitudes (sign is separate)
E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

_ACTIVE_MODE = None


def set_active_mode(mode):
    """Select FP8 or NVFP4 for dual-mode layers (None = default NVFP4)."""
    global _ACTIVE_MODE
    if mode not in (None, "fp8", "nvfp4"):
        raise ValueError(mode)
    _ACTIVE_MODE = mode


def get_active_mode():
    return _ACTIVE_MODE


SCOPES = {
    "trunk": (
        "input_embedder",
        "s_init",
        "rel_pos",
        "token_bonds",
        "token_bonds_type",
        "contact_conditioning",
        "s_recycle",
        "z_recycle",
        "template_module",
        "msa_module",
        "pairformer_module",
        "distogram_module",
        "bfactor_module",
    ),
    "diffusion": ("structure_module", "diffusion_conditioning"),
    "diffusion_conditioning": ("diffusion_conditioning",),
    "diffusion_token": ("structure_module.score_model.token_transformer", "structure_module.score_model.s_to_a_linear"),
    "diffusion_token_early": tuple(f"structure_module.score_model.token_transformer.layers.{i}" for i in range(0, 8)),
    "diffusion_token_mid": tuple(f"structure_module.score_model.token_transformer.layers.{i}" for i in range(8, 16)),
    "diffusion_token_late": tuple(f"structure_module.score_model.token_transformer.layers.{i}" for i in range(16, 24)),
    "diffusion_atom": ("structure_module.score_model.atom_attention_encoder", "structure_module.score_model.atom_attention_decoder"),
    "diffusion_single": ("structure_module.score_model.single_conditioner",),
    "structure_module": ("structure_module",),
    "confidence": ("confidence_module",),
    "affinity": ("affinity_module", "affinity_module1", "affinity_module2"),
}


def _quantize_nvfp4_2d(w: torch.Tensor, block: int = 16):
    out_f, in_f = w.shape
    if in_f % block != 0:
        raise ValueError(f"NVFP4 needs in_features % {block} == 0, got {in_f}")
    wb = w.detach().float().reshape(out_f, in_f // block, block)
    amax = wb.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 6.0, torch.ones_like(amax))
    global_scale = (scale.max() / 448.0).clamp_min(1e-12)
    scale_fp8 = (scale / global_scale).to(torch.float8_e4m3fn)
    scale_deq = scale_fp8.float() * global_scale
    q = (wb / scale_deq).clamp(-6.0, 6.0)
    absq = q.abs()
    idx = (absq.unsqueeze(-1) - E2M1_VALUES.to(q.device)).abs().argmin(dim=-1)
    sign = (q < 0).to(torch.uint8)
    code = idx.to(torch.uint8) | (sign << 3)
    flat = code.reshape(out_f, in_f)
    packed = (flat[:, 0::2] | (flat[:, 1::2] << 4)).to(torch.uint8)
    return packed.contiguous(), scale_fp8.reshape(out_f, -1).contiguous(), global_scale.reshape(1).contiguous()


def _dequantize_nvfp4(packed, scales, global_scale, out_f, in_f, block=16, dtype=torch.bfloat16):
    nblocks = in_f // block
    codes = torch.empty((out_f, in_f), dtype=torch.uint8, device=packed.device)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = (packed >> 4) & 0x0F
    idx = (codes & 0x07).long()
    sign = torch.where((codes & 0x08) != 0, -1.0, 1.0)
    vals = E2M1_VALUES.to(packed.device)[idx] * sign
    vals = vals.reshape(out_f, nblocks, block)
    s = scales.float().reshape(out_f, nblocks, 1) * global_scale.float().reshape(1, 1, 1)
    return (vals * s).reshape(out_f, in_f).to(dtype)


def _quantize_fp8_2d(w: torch.Tensor):
    out_f, _ = w.shape
    amax = w.detach().float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 448.0).float()
    q = (w.detach().float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _quantize_int8_2d(w: torch.Tensor):
    amax = w.detach().float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 127.0).float()
    q = torch.round(w.detach().float() / scale).clamp(-127.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.contiguous()


class PrecisionLinear(nn.Module):
    """Drop-in nn.Linear replacement holding a quantized weight."""

    def __init__(self, linear: nn.Linear, mode: str = "nvfp4", block: int = 16, awq_scale=None):
        super().__init__()
        if mode not in {"nvfp4", "fp8", "int8", "dual", "nvfp4a4", "fp8a8", "w4a8", "w4a16"}:
            raise ValueError(mode)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.mode = mode
        self.block = block
        self._cache = None
        self._cache_key = None
        self.register_buffer("rot", None, persistent=False)
        self.rot_block = 0
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        w = linear.weight.detach().float()
        self.register_buffer("awq_scale", None, persistent=False)
        if awq_scale is not None and mode in ("nvfp4", "dual", "nvfp4a4", "w4a8"):
            _s = awq_scale.detach().float().to(w.device).flatten()
            if _s.numel() == w.shape[1]:
                self.awq_scale = _s
                w = w * _s.unsqueeze(0)
        elif os.getenv("BOLTZ_AWQ_LITE") == "1" and mode in ("nvfp4", "dual", "nvfp4a4"):
            # Weight-only AWQ proxy: balance input-channel magnitudes before
            # block quantization; the exact inverse is applied in forward().
            _s = w.abs().mean(dim=0).clamp_min(1e-6).pow(0.5)
            _s = (_s / _s.mean()).clamp(0.1, 10.0)
            self.awq_scale = _s
            w = w * _s.unsqueeze(0)
        if mode == "fp8a8":
            _amax = w.abs().amax().clamp_min(1e-12)
            _s = (_amax / 448.0).to(torch.float32).reshape(())
            _q = (w / _s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            self.register_buffer("qweight", _q.contiguous(), persistent=False)
            self.register_buffer("scale", _s.contiguous(), persistent=False)
        elif mode in ("nvfp4a4", "w4a8", "w4a16"):
            from boltz.nvfp4_a4 import pack_weight
            if mode == "nvfp4a4" and os.getenv("BOLTZ_A4_ROT") == "1":
                block = int(os.getenv("BOLTZ_A4_ROT_BLOCK", "64"))
                if w.shape[1] % block == 0:
                    from boltz.nvfp4_a4 import hadamard_block, weight_rotate
                    self.rot = hadamard_block(block, w.device, torch.float32)
                    self.rot_block = block
                    w = weight_rotate(w, self.rot, block)
            wq, ws, wp = pack_weight(w)
            self.register_buffer("wq", wq, persistent=False)
            self.register_buffer("ws", ws, persistent=False)
            self.register_buffer("wp", wp, persistent=False)
        elif mode == "dual":
            packed, scales, gs = _quantize_nvfp4_2d(w, block)
            self.register_buffer("packed", packed, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.register_buffer("global_scale", gs, persistent=False)
            q8, s8 = _quantize_fp8_2d(w)
            self.register_buffer("qweight_fp8", q8, persistent=False)
            self.register_buffer("scale_fp8", s8, persistent=False)
        elif mode == "nvfp4":
            packed, scales, gs = _quantize_nvfp4_2d(w, block)
            self.register_buffer("packed", packed, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.register_buffer("global_scale", gs, persistent=False)
        elif mode == "fp8":
            q, s = _quantize_fp8_2d(w)
            self.register_buffer("qweight", q, persistent=False)
            self.register_buffer("scale", s, persistent=False)
        else:
            q, s = _quantize_int8_2d(w)
            self.register_buffer("qweight", q, persistent=False)
            self.register_buffer("scale", s, persistent=False)

    def _dequant(self, device, dtype):
        effective = self.mode
        if self.mode == "dual":
            effective = _ACTIVE_MODE or "nvfp4"
        key = (device, dtype, effective)
        no_cache = os.getenv("BOLTZ_QUANT_NO_CACHE") == "1"
        if no_cache:
            self._cache = None
            self._cache_key = None
        elif self._cache_key == key:
            return self._cache
        if effective == "nvfp4":
            w = _dequantize_nvfp4(
                self.packed, self.scales, self.global_scale,
                self.out_features, self.in_features, self.block, dtype,
            )
        elif effective == "fp8":
            qw = self.qweight_fp8 if self.mode == "dual" else self.qweight
            sc = self.scale_fp8 if self.mode == "dual" else self.scale
            w = (qw.to(device).float() * sc.to(device).float()).to(dtype)
        else:
            w = (self.qweight.to(device).float() * self.scale.to(device).float()).to(dtype)
        if not no_cache:
            self._cache = w
            self._cache_key = key
        return w

    @property
    def weight(self):
        """Dequantized weight for code paths that read .weight directly."""
        if self.mode == "w4a16":
            from boltz.nvfp4_a4 import dequant_weight
            return dequant_weight(self.wq, self.ws, self.wp).to(torch.float32)
        if self.mode == "w4a8":
            from boltz.nvfp4_a8 import nvfp4_a8_linear
            if self.awq_scale is not None:
                x = x / self.awq_scale
            return nvfp4_a8_linear(x, self.wq, self.ws, self.wp, self.bias)
        if self.mode == "fp8a8":
            return (self.qweight.float() * self.scale).float()
        if self.mode == "w4a8":
            from boltz.nvfp4_a4 import dequant_weight
            return dequant_weight(self.wq, self.ws, self.wp)
        if self.mode == "nvfp4a4":
            from boltz.nvfp4_a4 import dequant_weight, weight_rotate
            w = dequant_weight(self.wq, self.ws, self.wp)
            if self.rot is not None:
                # H is symmetric and orthogonal; rotate columns back.
                w = weight_rotate(w, self.rot, self.rot_block)
            return w
        device = self.packed.device if self.mode in ("nvfp4", "dual") else self.qweight.device
        return self._dequant(device, torch.float32)

    def forward(self, x):
        if self.mode == "w4a16":
            from boltz.nvfp4_a4 import dequant_weight
            if self.awq_scale is not None:
                x = x / self.awq_scale
            key = (x.device, x.dtype)
            if self._cache_key != key:
                self._cache = dequant_weight(self.wq, self.ws, self.wp).to(x.dtype)
                self._cache_key = key
            return F.linear(x, self._cache, self.bias)
        if self.mode == "w4a8":
            from boltz.nvfp4_a8 import nvfp4_a8_linear
            if self.awq_scale is not None:
                x = x / self.awq_scale
            return nvfp4_a8_linear(x, self.wq, self.ws, self.wp, self.bias)
        if self.mode == "fp8a8":
            from torch.nn.functional import scaled_mm, ScalingType
            x2 = x.reshape(-1, x.shape[-1]).float()
            _sa = (x2.abs().amax() / 448.0).clamp_min(1e-12).to(torch.float32).reshape(())
            _xq = (x2 / _sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            out = scaled_mm(
                _xq, self.qweight.t(), _sa, ScalingType.TensorWise,
                self.scale, ScalingType.TensorWise, output_dtype=torch.bfloat16,
            )
            if self.bias is not None:
                out.add_(self.bias)
            return out.reshape(*x.shape[:-1], out.shape[-1]).to(x.dtype)
        if self.mode == "nvfp4a4":
            from boltz.nvfp4_a4 import nvfp4_a4_linear, feature_rotate
            if self.awq_scale is not None:
                x = x / self.awq_scale
            if self.rot is not None:
                x = feature_rotate(x, self.rot, self.rot_block)
            return nvfp4_a4_linear(x, self.wq, self.ws, self.wp, self.bias)
        if self.awq_scale is not None:
            x = x / self.awq_scale.to(device=x.device, dtype=x.dtype)
        w = self._dequant(x.device, x.dtype)
        return F.linear(x, w, self.bias)

    def _apply(self, fn, recurse=True):
        self._cache = None
        self._cache_key = None
        return super()._apply(fn, recurse)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}, block={self.block}"


def _match_scope(name: str, scope: str) -> bool:
    if scope == "all":
        return True
    return any(name == p or name.startswith(p + ".") for p in SCOPES[scope])


def apply_quantization(model: nn.Module, mode: str, scope: str = "all", block: int = 16):
    replaced, skipped = [], []
    total_params = sum(p.numel() for p in model.parameters())

    def rec(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and _match_scope(full, scope):
                if child.in_features < 16 or (mode in ("nvfp4", "dual") and child.in_features % block != 0) or (mode in ("nvfp4a4", "fp8a8", "w4a8", "w4a16") and (child.in_features % 64 != 0 or child.out_features % 16 != 0)):
                    skipped.append((full, child.in_features, child.out_features))
                    continue
                setattr(module, name, PrecisionLinear(child, mode, block))
                replaced.append(full)
            else:
                rec(child, full)

    rec(model)
    quant_params = sum(m.out_features * m.in_features for n, m in model.named_modules() if isinstance(m, PrecisionLinear))
    print(f"[quant] mode={mode} scope={scope} block={block}")
    print(f"[quant] replaced={len(replaced)} linear layers ({quant_params:,} of {total_params:,} params)")
    if skipped:
        print(f"[quant] kept in native precision ({len(skipped)}):")
        for n, i, o in skipped[:20]:
            print(f"[quant]   {n}  in={i} out={o}")
    return replaced, skipped


def apply_quantization_recipe(model: nn.Module, recipe: str, block: int = 16):
    """Apply a per-scope mixed-precision recipe, e.g. 'trunk=fp8,diffusion=nvfp4'.

    Scopes not named in the recipe stay in native precision.  This is the
    mixed-precision path used for the deployment-recipe experiments.
    """
    parsed: dict[str, str] = {}
    for part in recipe.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"bad recipe item: {part!r}")
        scope, mode = (x.strip() for x in part.split("=", 1))
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; choose from {sorted(SCOPES)}")
        if mode not in {"nvfp4", "fp8", "int8", "dual", "nvfp4a4", "fp8a8", "w4a8", "w4a16", "none", "bf16"}:
            raise ValueError(f"unknown mode {mode!r}")
        parsed[scope] = mode

    def scope_for(name: str):
        for scope in ("affinity", "trunk", "diffusion_conditioning", "diffusion_token_early", "diffusion_token_mid", "diffusion_token_late", "diffusion_token", "diffusion_atom", "diffusion_single", "structure_module", "diffusion", "confidence"):
            if scope in parsed and _match_scope(name, scope):
                return scope
        return None

    replaced, skipped = [], []
    counts: dict[str, int] = {}
    total_params = sum(p.numel() for p in model.parameters())
    _awq = {}
    _awq_path = os.getenv("BOLTZ_AWQ_SCALES")
    if _awq_path:
        _awq = torch.load(_awq_path, map_location="cpu", weights_only=True)
        print(f"[quant] loaded {len(_awq)} AWQ scales from {_awq_path}")

    def rec(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                scope = scope_for(full)
                mode = parsed.get(scope) if scope else None
                if mode in (None, "none", "bf16"):
                    continue
                if child.in_features < 16 or (mode in ("nvfp4", "dual") and child.in_features % block != 0) or (mode in ("nvfp4a4", "fp8a8", "w4a8", "w4a16") and (child.in_features % 64 != 0 or child.out_features % 16 != 0)):
                    skipped.append((full, child.in_features, child.out_features))
                    continue
                setattr(module, name, PrecisionLinear(child, mode, block, _awq.get(full)))
                replaced.append((full, mode))
                counts[mode] = counts.get(mode, 0) + 1
            else:
                rec(child, full)

    rec(model)
    quant_params = sum(m.out_features * m.in_features for n, m in model.named_modules() if isinstance(m, PrecisionLinear))
    print(f"[quant] recipe={parsed} block={block}")
    print(f"[quant] replaced={len(replaced)} linear layers ({quant_params:,} of {total_params:,} params) counts={counts}")
    if skipped:
        print(f"[quant] kept in native precision ({len(skipped)}):")
        for n, i, o in skipped[:20]:
            print(f"[quant]   {n}  in={i} out={o}")
    return replaced, skipped


class QATLinear(nn.Module):
    """Linear with fake-quantized weights and a straight-through estimator.

    The full-precision weight stays trainable; forward uses the quantize-dequantize
    weight and passes gradients through as if the quantizer were identity.
    """

    def __init__(self, linear: nn.Linear, mode: str = "nvfp4", block: int = 16):
        super().__init__()
        if mode not in {"nvfp4", "fp8"}:
            raise ValueError(mode)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.mode = mode
        self.block = block
        self.weight = nn.Parameter(linear.weight.detach().clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def _fake_quant(self, w):
        if self.mode == "nvfp4":
            packed, scales, gs = _quantize_nvfp4_2d(w, self.block)
            dq = _dequantize_nvfp4(packed, scales, gs, self.out_features,
                                   self.in_features, self.block, w.dtype)
        else:
            q, scale = _quantize_fp8_2d(w)
            dq = (q.float() * scale.float()).to(w.dtype)
        return w + (dq - w).detach()

    def forward(self, x):
        return F.linear(x, self._fake_quant(self.weight), self.bias)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}, block={self.block}"


def apply_qat(model: nn.Module, mode: str = "nvfp4", scope: str = "confidence", block: int = 16):
    """Replace Linear layers in a scope with QATLinear (training-time fake quant)."""
    replaced = []

    def rec(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and _match_scope(full, scope):
                if child.in_features % block != 0:
                    print(f"[qat] skip {full}: in_features {child.in_features} % {block} != 0")
                    continue
                setattr(module, name, QATLinear(child, mode, block))
                replaced.append(full)
            else:
                rec(child, full)

    rec(model)
    print(f"[qat] mode={mode} scope={scope} block={block} replaced={len(replaced)} linear layers")
    return replaced
