"""
8-bit weight storage for PersonaPlex transformer linear layers.

Technique: per-output-channel int8 quantization with FP16 scales. Weights are
stored as int8 tensors on the GPU (true 8-bit resident storage, roughly half
the VRAM of BF16) and dequantized to the input dtype on-the-fly during
forward. Compute happens in the input precision (FP16/BF16); only storage is
8-bit. This is the same approach as the community ComfyUI_PersonaPlexMF
project (MIT, https://github.com/squarewulf/ComfyUI_PersonaPlexMF,
commit 3607fa0e1b9e94a924b58962bd6a39f6c3e6a0c6, quantize.py), reimplemented
here with stricter skip rules so that only transformer backbone linear layers
are quantized and audio-sensitive components (Mimi codec, depformer, audio
heads, text head, norms, embeddings, gating linears) remain at FP16/BF16.

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES (MIT, via upstream
personaplex); Copyright (c) Kyutai (MIT, via upstream moshi); adapted from
the community ComfyUI_PersonaPlexMF project.
"""

from __future__ import annotations

import gc
from typing import Optional

import torch
import torch.nn as nn


class QuantizedLinear(nn.Module):
    """Linear layer with per-output-channel int8 weight storage + FP16 scale.

    The weight is stored quantized (int8 + FP16 scale per output channel) and
    dequantized inside ``forward``. Bias is FP16. Storage for the weight is
    ~1 byte/element instead of 2 (BF16) or 4 (FP32).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_quantized",
            torch.zeros(out_features, in_features, dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale", torch.zeros(out_features, dtype=torch.float16)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "QuantizedLinear":
        quantized = cls(
            linear.in_features, linear.out_features, bias=linear.bias is not None
        )
        weight = linear.weight.data.float()
        # Per-output-channel quantization. Weights have shape [out, in].
        weight_max = weight.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-8)
        scale = weight_max / 127.0
        weight_quantized = (weight / scale).round().clamp(-127, 127).to(torch.int8)
        quantized.weight_quantized.copy_(weight_quantized)
        quantized.weight_scale.copy_(scale.squeeze().half())
        if linear.bias is not None:
            quantized.bias.data.copy_(linear.bias.data.half())
        return quantized

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize on-the-fly into the input dtype.
        weight = self.weight_quantized.float() * self.weight_scale.unsqueeze(1).float()
        weight = weight.to(x.dtype)
        return nn.functional.linear(x, weight, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# Default skip patterns: names of modules that must NOT be quantized.
# - norms, embeddings, lm/text head, audio codebook heads (linears.*),
#   depformer, gating (SwiGLU in/out), attention output projections.
# Quantizing these is either harmful (embedding/norm numerics) or provides
# negligible memory benefit for small layers while risking audio quality.
DEFAULT_SKIP_PATTERNS = [
    "norm",
    "embed",
    "emb",
    "lm_head",
    "text_linear",
    "linears",  # audio codebook heads (dep_q) — keep FP16/BF16
    "depformer",
    "gating",
    "linear_in",
    "linear_out",
    "out_proj",  # attention + Mimi output projections
]


def quantize_linear_layers(
    model: nn.Module,
    skip_patterns: Optional[list] = None,
    min_size: int = 1024 * 1024,
    only_in: Optional[str] = None,
) -> dict:
    """Replace eligible ``nn.Linear`` modules with ``QuantizedLinear`` in place.

    Args:
        model: Module tree to modify (e.g. ``lm.transformer``).
        skip_patterns: Substring patterns; any module whose qualified name
            contains one is left untouched.
        min_size: Minimum ``in_features * out_features`` to bother quantizing.
        only_in: If given, only modules whose qualified name starts with this
            prefix are considered (e.g. "transformer").

    Returns:
        Dict with counts and a list of quantized module names for the log.
    """
    if skip_patterns is None:
        skip_patterns = DEFAULT_SKIP_PATTERNS

    replaced = 0
    skipped = 0
    names_quantized: list[str] = []
    names_skipped: list[str] = []

    named = dict(model.named_modules())
    replacements = []
    for name, module in named.items():
        if not isinstance(module, nn.Linear):
            continue
        if only_in is not None and not name.startswith(only_in):
            skipped += 1
            continue
        if any(p in name.lower() for p in skip_patterns):
            skipped += 1
            names_skipped.append(name)
            continue
        layer_size = module.in_features * module.out_features
        if layer_size < min_size:
            skipped += 1
            names_skipped.append(name)
            continue
        parts = name.rsplit(".", 1)
        if len(parts) == 2:
            parent_name, attr_name = parts
            parent = named[parent_name]
        else:
            parent = model
            attr_name = name
        replacements.append((parent, attr_name, module, name))

    for parent, attr_name, module, name in replacements:
        q = QuantizedLinear.from_linear(module)
        # Preserve the original module name hints where possible.
        q.weight_quantized = q.weight_quantized.contiguous()
        setattr(parent, attr_name, q)
        del module
        replaced += 1
        names_quantized.append(name)

    if replaced:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "replaced": replaced,
        "skipped": skipped,
        "quantized": names_quantized,
        "skipped_names": names_skipped,
    }
