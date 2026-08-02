import sys, os, glob
sys.path.insert(0, "/app/personaplex/moshi")
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ["NO_CUDA_GRAPH"] = "1"

import torch
from moshi.models import loaders
from quantized_linear import quantize_linear_layers, quantize_attention_in_proj

cands = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/model.safetensors")
mimi_path = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/tokenizer-e351c8d8-checkpoint125.safetensors")[0]
mimi = loaders.get_mimi(mimi_path, "cpu").to(torch.float16).to("cuda")
lm = loaders.get_moshi_lm(cands[0], device="cpu", dtype=torch.bfloat16)
lm.eval()
quantize_linear_layers(lm, min_size=1024*1024)
quantize_attention_in_proj(lm)
lm = lm.to("cuda")

def mem(tag):
    free, total = torch.cuda.mem_get_info()
    print(f"[{tag}] allocated={torch.cuda.memory_allocated()/2**30:.2f}GiB free={free/2**30:.2f}GiB", flush=True)

mem("after-load")

# 1) tiny matmul FIRST (does cuBLAS init at all?)
try:
    a = torch.randn(64, 64, device="cuda"); b = torch.randn(64, 64, device="cuda")
    c = a @ b; torch.cuda.synchronize()
    print("[tiny matmul] OK", flush=True)
except Exception as e:
    print("[tiny matmul] FAIL:", e, flush=True)

# 2) the exact dequant + bf16 linear
from quantized_linear import QuantizedLinear
w = torch.randn(12288, 4096, dtype=torch.bfloat16, device="cuda")
x = torch.randn(1, 1, 4096, dtype=torch.bfloat16, device="cuda")
try:
    y = torch.nn.functional.linear(x, w); torch.cuda.synchronize()
    print("[bf16 linear randn] OK", flush=True)
except Exception as e:
    print("[bf16 linear randn] FAIL:", e, flush=True)

# 3) with a dequantized-from-int8 weight
q = QuantizedLinear.from_param(w)
wd = q.weight
try:
    y = torch.nn.functional.linear(x, wd); torch.cuda.synchronize()
    print("[bf16 linear dequant] OK", flush=True)
except Exception as e:
    print("[bf16 linear dequant] FAIL:", e, flush=True)
print("DONE")
