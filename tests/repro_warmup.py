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
stats = quantize_linear_layers(lm, min_size=1024*1024)
n = quantize_attention_in_proj(lm)
print("quantized", stats["replaced"], "linears +", n, "in_proj", flush=True)
lm = lm.to("cuda")

def mem(tag):
    free, total = torch.cuda.mem_get_info()
    print(f"[{tag}] allocated={torch.cuda.memory_allocated()/2**30:.2f}GiB free={free/2**30:.2f}GiB", flush=True)

mem("after-load")

from moshi.models.lm import LMGen
# Minimal LMGen-like step to trigger the first attention forward
frame = torch.zeros(1, 1, 1920, dtype=torch.float32, device="cuda")
codes = mimi.encode(frame.to(torch.float16))
print("codes", codes.shape, codes.dtype, flush=True)
mem("after-mimi-encode")

# First LM forward equivalent: create the transformer input
# Use the real LMGen path via the server's lm model directly:
from moshi.models.lm import LMGen
gen = LMGen(lm, device="cuda", sample_rate=24000, frame_rate=12.5)
with gen.streaming():
    for c in range(codes.shape[-1]):
        mem(f"before-step-{c}")
        out = gen.step(codes[:, :, c:c+1])
        mem(f"after-step-{c}")
        if out is not None:
            print("step out", out.shape if hasattr(out, "shape") else type(out), flush=True)
        break  # just one step
print("DONE")
