import sys, os, glob, time
sys.path.insert(0, "/app/personaplex/moshi")
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ["NO_CUDA_GRAPH"] = "1"
import torch
from moshi.models import loaders
from quantized_linear import quantize_linear_layers, quantize_attention_in_proj, convert_gating_and_out_proj_to_bnb

cands = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/model.safetensors")[0]
mimi_path = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/tokenizer-e351c8d8-checkpoint125.safetensors")[0]
mimi = loaders.get_mimi(mimi_path, "cpu").to(torch.float16).to("cuda")
lm = loaders.get_moshi_lm(cands, device="cpu", dtype=torch.bfloat16)
lm.eval()
quantize_linear_layers(lm, min_size=1024*1024)
quantize_attention_in_proj(lm)
convert_gating_and_out_proj_to_bnb(lm)
from moshi.modules.transformer import StreamingMultiheadAttention
for name, attn in lm.named_modules():
    if isinstance(attn, StreamingMultiheadAttention) and attn.context is not None:
        attn.context = 1536
lm = lm.to("cuda")

# cuBLAS warmup (before cuDNN)
_w = torch.ones(8, 8, device="cuda"); _w = _w @ _w; torch.cuda.synchronize()

from moshi.models.lm import LMGen
gen = LMGen(lm, device="cuda", sample_rate=24000, frame_rate=12.5)
frame = torch.zeros(1, 1, 1920, dtype=torch.float32, device="cuda")

times = []
with gen.streaming(1):
    for i in range(16):
        codes = mimi.encode(frame.to(torch.float16))
        t0 = time.perf_counter()
        out = gen.step(codes[:, :, 0:1])
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        times.append(dt)
        if i >= 4:  # skip warmup steps
            pass
print(f"step times ms (last 12): {[round(t,1) for t in times[-12:]]}")
print(f"avg step ms: {sum(times[-12:])/len(times[-12:]):.1f}  (budget: 80ms)")
print(f"mimi encode avg ms: ", end="")
t0 = time.perf_counter()
for i in range(10):
    codes = mimi.encode(frame.to(torch.float16))
torch.cuda.synchronize()
print(f"{(time.perf_counter()-t0)*100:.1f}")
print("DONE")
