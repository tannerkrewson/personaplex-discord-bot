import sys, os, glob
sys.path.insert(0, "/app/personaplex/moshi")
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ["NO_CUDA_GRAPH"] = "1"
import torch
from moshi.models import loaders
from quantized_linear import quantize_linear_layers, quantize_attention_in_proj

cands = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/model.safetensors")[0]
mimi_path = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/tokenizer-e351c8d8-checkpoint125.safetensors")[0]
mimi = loaders.get_mimi(mimi_path, "cpu").to(torch.float16).to("cuda")
lm = loaders.get_moshi_lm(cands, device="cpu", dtype=torch.bfloat16)
lm.eval()
quantize_linear_layers(lm, min_size=1024*1024)
quantize_attention_in_proj(lm)
lm = lm.to("cuda")

def mem(tag):
    free, total = torch.cuda.mem_get_info()
    print(f"[{tag}] alloc={torch.cuda.memory_allocated()/2**30:.2f} free={free/2**30:.2f}", flush=True)

mem("after-load")
# tiny matmul first
a = torch.randn(64, 64, device="cuda"); c = a @ a; torch.cuda.synchronize()
print("[tiny matmul] OK", flush=True)

# check the in_proj ql device for layer 0
from moshi.modules.transformer import StreamingMultiheadAttention
for name, attn in lm.named_modules():
    if isinstance(attn, StreamingMultiheadAttention):
        print(f"[attn {name}] in_proj_ql wq={attn._in_proj_ql.weight_quantized.device} ctx={attn.context}", flush=True)
        break

# mimic the patched forward dequant for layer 0
attn0 = None
for name, attn in lm.named_modules():
    if isinstance(attn, StreamingMultiheadAttention):
        attn0 = attn; break
wd = attn0._in_proj_ql.weight
print(f"[dequant layer0] {wd.dtype} {wd.device} {tuple(wd.shape)}", flush=True)
x = torch.randn(1, 1, 4096, dtype=torch.bfloat16, device="cuda")
y = torch.nn.functional.linear(x, wd)
torch.cuda.synchronize()
print("[linear w/ dequant layer0 weight] OK", flush=True)

# now the real step
from moshi.models.lm import LMGen
frame = torch.zeros(1, 1, 1920, dtype=torch.float32, device="cuda")
codes = mimi.encode(frame.to(torch.float16))
gen = LMGen(lm, device="cuda", sample_rate=24000, frame_rate=12.5)
with gen.streaming(1):
    out = gen.step(codes[:, :, 0:1])
    torch.cuda.synchronize()
    print("[lm step] OK", flush=True)
print("DONE")
