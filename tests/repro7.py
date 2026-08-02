import sys, os, glob, time
sys.path.insert(0, "/app/personaplex/moshi")
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ["NO_CUDA_GRAPH"] = "1"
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
frame = torch.zeros(1, 1, 1920, dtype=torch.float32, device="cuda")

# time components of the step
t_main = t_dep = t_text = 0.0
n = 12
with gen.streaming(1):
    for i in range(n):
        codes = mimi = None
        # we need codes; reuse the lmgen cache path via graphed_main directly
        state = gen._streaming_state
        # fake an input token
        t0 = time.perf_counter()
        out = gen.step(torch.zeros(1, 8, 1, dtype=torch.long, device="cuda"))
        torch.cuda.synchronize()
        t_step = time.perf_counter() - t0
        if i >= 4:
            print(f"step {i}: {t_step*1000:.1f} ms")
print("DONE")
