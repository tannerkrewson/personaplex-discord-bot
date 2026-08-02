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

t_main = 0.0
t_dep = 0.0
n_ok = 0
with gen.streaming(1):
    state = gen._streaming_state
    for i in range(14):
        # mimic prepare_step_input then time graphed_main and graphed_depth separately
        prep = gen.prepare_step_input(input_tokens=torch.zeros(1, 8, 1, dtype=torch.long, device="cuda"))
        if prep is None:
            continue
        input_, provided_, target_, mpos, tpos = prep
        t0 = time.perf_counter()
        transformer_out, text_logits = state.graphed_main(input_)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        # extract next_text like process_transformer_output does (simplified)
        sampled = torch.zeros(1, dtype=torch.long, device="cuda")
        next_text = torch.where(provided_[:, 0, 0], target_[:, 0, 0], sampled)
        sa = state.graphed_depth(next_text, transformer_out, target_[:, lm.audio_offset:, 0], provided_[:, lm.audio_offset:, 0])
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= 6:
            t_main += (t1 - t0) * 1000
            t_dep += (t2 - t1) * 1000
            n_ok += 1
print(f"transformer+text (graphed_main): {t_main/n_ok:.1f} ms")
print(f"depformer (graphed_depth):      {t_dep/n_ok:.1f} ms")
print("DONE")
