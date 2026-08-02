import sys, os
sys.path.insert(0, "/app/container/runtime")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ["NO_CUDA_GRAPH"] = "1"
import torch
from quantized_linear import QuantizedLinear

# Replicate the real load path: build from CPU weights, then .to("cuda")
w_cpu = torch.randn(12288, 4096, dtype=torch.bfloat16)
q = QuantizedLinear.from_param(w_cpu)
print("[q] buffers:", {k: (str(v.dtype), str(v.device)) for k, v in q.named_buffers()}, flush=True)
q = q.to("cuda")
print("[q after to(cuda)] buffers:", {k: (str(v.dtype), str(v.device)) for k, v in q.named_buffers()}, flush=True)

free, total = torch.cuda.mem_get_info()
print(f"[free] {free/2**30:.2f}GiB", flush=True)

x = torch.randn(1, 1, 4096, dtype=torch.bfloat16, device="cuda")
wd = q.weight
print("[dequant] dtype", wd.dtype, "device", wd.device, "shape", tuple(wd.shape), flush=True)
y = torch.nn.functional.linear(x, wd)
torch.cuda.synchronize()
print("[linear dequant] OK", y.shape, flush=True)

# forward path
y2 = q(x)
torch.cuda.synchronize()
print("[q.forward] OK", y2.shape, flush=True)
print("DONE")
