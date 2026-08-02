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
    dequantized inside ``forward`` (or on demand via the ``.weight``
    property, used by fused gating kernels that read ``.weight`` directly).
    Bias is FP16. Storage for the weight is ~1 byte/element instead of 2
    (BF16) or 4 (FP32).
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
        return cls.from_param(linear.weight.detach(), linear.bias.detach() if linear.bias is not None else None)

    @classmethod
    def from_param(cls, weight: torch.Tensor, bias: torch.Tensor | None = None) -> "QuantizedLinear":
        """Build a QuantizedLinear from a raw [out, in] weight tensor (e.g. the
        attention's ``in_proj_weight`` parameter which is not an nn.Linear)."""
        out_f, in_f = weight.shape
        quantized = cls(in_f, out_f, bias=bias is not None)
        w = weight.float()
        weight_max = w.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-8)
        scale = weight_max / 127.0
        wq = (w / scale).round().clamp(-127, 127).to(torch.int8)
        quantized.weight_quantized.copy_(wq)
        quantized.weight_scale.copy_(scale.squeeze().half())
        if bias is not None:
            quantized.bias.data.copy_(bias.half())
        return quantized

    def dequantized_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        if dtype is None:
            dtype = torch.bfloat16  # model runs BF16
        # Dequantize directly into the target dtype — never materialize an
        # FP32 [out, in] intermediate (that doubles transient VRAM and OOMs
        # on 16 GB during warmup). int8 -> bf16 cast is direct.
        scale = self.weight_scale.to(dtype).unsqueeze(1)
        return self.weight_quantized.to(dtype) * scale

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized weight view, for code that reads ``linear.weight``
        directly (e.g. the fused gating kernel). Allocates transiently."""
        return self.dequantized_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize on-the-fly into the input dtype.
        weight = self.dequantized_weight(x.dtype)
        return nn.functional.linear(x, weight, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# Default skip patterns: names of modules that must NOT be quantized.
# - norms, embeddings, lm/text head, audio codebook heads (linears.*).
# The main transformer's SwiGLU gating (``gating.linear_in/linear_out``) and
# attention projections ARE quantized: they are the bulk of the 8.4B params
# and cannot stay BF16 on a 16 GB GPU.
# The depformer is included UNLESS PERSONAPLEX_QUANT_DEPFORMER=0 (see
# launch.py): its 16-way per-step gating costs as much as the whole
# transformer (40 ms of the 65 ms step) and must be quantized to reach
# realtime on this GPU.
DEFAULT_SKIP_PATTERNS = [
    "norm",
    "embed",
    "emb",
    "lm_head",
    "text_linear",
    "linears",  # audio codebook heads (dep_q) — keep FP16/BF16
]


def quantize_linear_layers(
    model: nn.Module,
    skip_patterns: Optional[list] = None,
    min_size: int = 1024 * 1024,
) -> dict:
    """Replace eligible ``nn.Linear`` modules with ``QuantizedLinear`` in place.

    Args:
        model: Module tree to modify (e.g. ``lm``).
        skip_patterns: Substring patterns; any module whose qualified name
            contains one is left untouched.
        min_size: Minimum ``in_features * out_features`` to bother quantizing.

    Returns:
        Dict with counts and lists of quantized/skipped module names.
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


def quantize_attention_in_proj(lm: nn.Module) -> int:
    """Move the attention ``in_proj_weight`` (fused QKV) to bitsandbytes int8.

    Moshi stores the fused QKV projection as a bare Parameter
    (``self.in_proj_weight``), invisible to ``quantize_linear_layers``. We
    replace it with a bnb Linear8bitLt and install a full replacement
    ``forward`` for weights_per_step==0 attentions (mirroring upstream,
    using the bnb projection, casting outputs back to BF16 since bnb
    computes in FP16 while the model is BF16).
    """
    import bitsandbytes as bnb
    from einops import rearrange
    from moshi.modules.transformer import StreamingMultiheadAttention

    n = 0
    for name, attn in lm.named_modules():
        if not isinstance(attn, StreamingMultiheadAttention):
            continue
        if attn.weights_per_step != 0:
            continue  # multi_linear path reads in_proj_weight directly; skip
        w = attn.in_proj_weight.detach().contiguous()
        in_f, out_f = w.shape[1], w.shape[0]
        m = bnb.nn.Linear8bitLt(
            in_f, out_f, bias=False, has_fp16_weights=False, threshold=6.0,
        )
        m.weight = bnb.nn.Int8Params(w, requires_grad=False, has_fp16_weights=False)
        attn._in_proj_bnb = m
        # Tiny buffer under the original name keeps _init_streaming_state
        # working (it reads .device/.dtype for the KV cache = BF16).
        delattr(attn, "in_proj_weight")
        attn.register_buffer("in_proj_weight", torch.empty(0, dtype=torch.bfloat16))
        n += 1

    if n == 0:
        raise RuntimeError("quantize_attention_in_proj: no attention modules patched")

    orig_forward = StreamingMultiheadAttention.forward

    def patched_forward(self, query, key, value):
        if not hasattr(self, "_in_proj_bnb"):
            return orig_forward(self, query, key, value)
        state = self._streaming_state
        T = query.shape[1]
        if state is None:
            offset = torch.zeros(1, device=query.device, dtype=torch.long)
            offset_cpu = 0
        else:
            assert self.causal, "Streaming only available for causal"
            offset = state.offset
            offset_cpu = state.offset_cpu
        projected = self._in_proj_bnb(query).to(torch.bfloat16)
        q, k, v = rearrange(
            projected, "b t (p h d) -> p b h t d", p=3, h=self.num_heads
        )
        if self.rope:
            q, k = self.rope(q, k, offset, time_before_heads=False)
        k, v, pos_k = self._complete_kv(k, v)
        if self.causal:
            pos_k = pos_k.view(1, -1)
            pos_q = offset + torch.arange(T, device=q.device, dtype=torch.long).view(
                -1, 1
            )
            delta = pos_q - pos_k
            attn_bias = (pos_k >= 0) & (delta >= 0)
            if self.context is not None:
                attn_bias = attn_bias & (delta < self.context)
        else:
            attn_bias = None
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_bias, dropout_p=0.0)
        x = rearrange(x, "b h t d -> b t (h d)")
        x = self.out_proj(x).to(torch.bfloat16)
        if state is not None:
            state.offset.add_(T)
            state.offset_cpu += T
        return x

    StreamingMultiheadAttention.forward = patched_forward
    return n


def convert_gating_and_out_proj_to_bnb(lm: nn.Module) -> dict:
    """Move the main transformer's SwiGLU gating and attention out_proj to
    bitsandbytes ``Linear8bitLt`` (true int8 compute, no per-forward
    dequant). The depformer's gating (bf16, protected by the "depformer"
    prefix) keeps its original fused kernel via the patched forward.

    Requires bitsandbytes (installed in the personaplex image).
    """
    import bitsandbytes as bnb

    def to_bnb_linear(mod: nn.Linear | QuantizedLinear) -> bnb.nn.Linear8bitLt:
        if isinstance(mod, QuantizedLinear):
            w = mod.dequantized_weight(torch.bfloat16).detach().contiguous()
            bias = mod.bias.detach() if mod.bias is not None else None
        else:
            w = mod.weight.detach().contiguous()
            bias = mod.bias.detach() if mod.bias is not None else None
        out_f, in_f = w.shape
        m = bnb.nn.Linear8bitLt(
            in_f, out_f, bias=bias is not None,
            has_fp16_weights=False, threshold=6.0,
        )
        m.weight = bnb.nn.Int8Params(w, requires_grad=False, has_fp16_weights=False)
        if bias is not None:
            m.bias = nn.Parameter(bias)
        return m

    from moshi.modules.gating import ActivationGating, gating_forward_kernel
    from moshi.modules.transformer import StreamingMultiheadAttention

    n_gating = 0
    n_out = 0
    for name, mod in lm.named_modules():
        if isinstance(mod, ActivationGating):
            # Only convert gating whose linears were quantized (i.e. not
            # skipped via PERSONAPLEX_QUANT_DEPFORMER=0). Small bf16 matmuls
            # are faster than bnb for the depformer.
            if isinstance(mod.linear_in, QuantizedLinear):
                mod.linear_in = to_bnb_linear(mod.linear_in)
                mod.linear_out = to_bnb_linear(mod.linear_out)
                n_gating += 2
        elif isinstance(mod, StreamingMultiheadAttention) and mod.weights_per_step == 0:
            if isinstance(mod.out_proj, QuantizedLinear):
                mod.out_proj = to_bnb_linear(mod.out_proj)
                n_out += 1

    orig_gating_forward = ActivationGating.forward

    def _patched_gating_forward(self, x):
        if isinstance(self.linear_in, bnb.nn.Linear8bitLt):
            a = self.linear_in(x)
            b, t, _ = a.shape
            a = a.view(b, t, 2, -1)
            a = self.activation(a[..., 0, :]) * a[..., 1, :]
            return self.linear_out(a).to(torch.bfloat16)  # bnb computes fp16
        return orig_gating_forward(self, x)

    ActivationGating.forward = _patched_gating_forward

    print(f"[launch] bnb int8: {n_gating} gating linears + {n_out} out_proj converted", flush=True)
    return {"gating": n_gating, "out_proj": n_out}
