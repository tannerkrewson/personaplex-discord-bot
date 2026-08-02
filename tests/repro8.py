import sys, os, glob, time
sys.path.insert(0, "/app/personaplex/moshi")
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
# DO NOT set NO_CUDA_GRAPH — we want graphs
import torch
from moshi.models import loaders
from quantized_linear import quantize_linear_layers, quantize_attention_in_proj, convert_gating_and_out_proj_to_bnb

_w = torch.ones(8, 8, device="cuda"); _w = _w @ _w; torch.cuda.synchronize()
cands = glob.glob("/cache/huggingface/models--nvidia--personaplex-7b-v1/snapshots/*/model.safetensors")[0]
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

from moshi.models.lm import LMGen
gen = LMGen(lm, device="cuda", sample_rate=24000, frame_rate=12.5)
with gen.streaming(1):
    times = []
    for i in range(12):
        t0 = time.perf_counter()
        out = gen.step(torch.zeros(1, 8, 1, dtype=torch.long, device="cuda"))
        torch.cuda.synchronize()
        times.append((time.perf_counter()-t0)*1000)
    print("steps (last 8):", [round(t,1) for t in times[-8:]])
    print("avg:", round(sum(times[-8:])/8,1), "ms")
print("DONE")
