import sys, os, glob, time
sys.path.insert(0, "/app/personaplex/moshi")
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ["NO_CUDA_GRAPH"] = "1"
import torch, numpy as np, sphn
from moshi.models import loaders
from quantized_linear import quantize_linear_layers, quantize_attention_in_proj, convert_gating_and_out_proj_to_bnb
from moshi.models.lm import LMGen

_w = torch.ones(8, 8, device="cuda"); _w = _w @ _w; torch.cuda.synchronize()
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

gen = LMGen(lm, device="cuda", sample_rate=24000, frame_rate=12.5)
opus_w = sphn.OpusStreamWriter(24000)

tone = (np.sin(2*np.pi*440*np.arange(1920)/24000)*0.4).astype(np.float32)
frame_torch = torch.from_numpy(tone).to("cuda")[None, None]

def one_frame(i):
    chunk = frame_torch
    t0 = time.perf_counter()
    codes = mimi.encode(chunk.to(torch.float16))
    t1 = time.perf_counter()
    out = gen.step(codes[:, :, 0:1])
    t2 = time.perf_counter()
    pcm = None
    if out is not None:
        pcm = mimi.decode(out[:, 1:9]).float().cpu()
        t3 = time.perf_counter()
        opus_w.append_pcm(pcm[0, 0].numpy())
        opus_w.read_bytes()
    t4 = time.perf_counter()
    return (t1-t0)*1000, (t2-t1)*1000, (t3-t2)*1000 if pcm is not None else 0, (t4-t3)*1000 if pcm is not None else 0

with gen.streaming(1):
    acc = [0.0,0.0,0.0,0.0]
    _ng = torch.no_grad()
    _ng.__enter__()
    n = 16
    for i in range(n):
        parts = one_frame(i)
        if i >= 6:
            for j in range(4): acc[j] += parts[j]
    m = n - 6
    print(f"mimi.encode: {acc[0]/m:.1f} ms")
    print(f"lm.step:     {acc[1]/m:.1f} ms")
    print(f"mimi.decode: {acc[2]/m:.1f} ms")
    print(f"opus write:  {acc[3]/m:.1f} ms")
    print(f"TOTAL:       {(acc[0]+acc[1]+acc[2]+acc[3])/m:.1f} ms  (budget 80)")
print("DONE")
