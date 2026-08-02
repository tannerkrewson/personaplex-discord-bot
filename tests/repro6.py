import sys, os, glob, time
sys.path.insert(0, "/app/personaplex/moshi")
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ["NO_CUDA_GRAPH"] = "1"
import torch
from moshi.models import loaders
from quantized_linear import quantize_linear_layers, quantize_attention_in_proj, QuantizedLinear

_w = torch.ones(8, 8, device="cuda"); _w = _w @ _w; torch.cuda.synchronize()

cands = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/model.safetensors")[0]
lm = loaders.get_moshi_lm(cands, device="cpu", dtype=torch.bfloat16)
lm.eval()
quantize_linear_layers(lm, min_size=1024*1024)
quantize_attention_in_proj(lm)
from moshi.modules.transformer import StreamingMultiheadAttention
for name, attn in lm.named_modules():
    if isinstance(attn, StreamingMultiheadAttention) and attn.context is not None:
        attn.context = 1536
lm = lm.to("cuda")

# (a) dequant cost for all quantized modules
qls = [m for m in lm.modules() if isinstance(m, QuantizedLinear)]
t0 = time.perf_counter()
for _ in range(3):
    for m in qls:
        _ = m.dequantized_weight()
torch.cuda.synchronize()
print(f"(a) dequant all layers: {(time.perf_counter()-t0)/3*1000:.1f} ms", flush=True)

# (b) matmul cost with the dequantized weights (x @ w)
x = torch.randn(1, 1, 4096, dtype=torch.bfloat16, device="cuda")
t0 = time.perf_counter()
for _ in range(3):
    for m in qls:
        wd = m.dequantized_weight()
        y = torch.nn.functional.linear(x, wd)
torch.cuda.synchronize()
print(f"(b) dequant+linear all: {(time.perf_counter()-t0)/3*1000:.1f} ms", flush=True)

# (c) dequant to a cached fp16 and reuse (memory heavy — just measure compute)
t0 = time.perf_counter()
for _ in range(3):
    for m in qls:
        wd = m.dequantized_weight(torch.float16)
        y = torch.nn.functional.linear(x.to(torch.float16), wd)
torch.cuda.synchronize()
print(f"(c) dequant(fp16)+linear all: {(time.perf_counter()-t0)/3*1000:.1f} ms", flush=True)

# (d) pure GEMM traffic measure: read-only bf16 linear (no dequant)
t0 = time.perf_counter()
for _ in range(3):
    for m in qls:
        w = torch.randn(m.out_features, m.in_features, dtype=torch.bfloat16, device="cuda")
        y = torch.nn.functional.linear(x, w)
torch.cuda.synchronize()
print(f"(d) randn bf16 linear all: {(time.perf_counter()-t0)/3*1000:.1f} ms", flush=True)
print("num quantized:", len(qls), flush=True)
print("DONE")
