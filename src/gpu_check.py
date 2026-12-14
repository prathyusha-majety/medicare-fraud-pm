import os, time, importlib.metadata as md
import torch
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available(), "| GPUs visible:", torch.cuda.device_count())
print("GPU:", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))
free, total = torch.cuda.mem_get_info()
print(f"memory free {free/1e9:.1f} GB of {total/1e9:.1f} GB")
x = torch.randn(8192, 8192, device="cuda")
torch.cuda.synchronize(); t = time.time()
for _ in range(10):
    y = x @ x
torch.cuda.synchronize()
print(f"10 matmuls 8192x8192: {time.time()-t:.2f} s")
for p in ["tabm", "rtdl_revisiting_models", "scikit-learn", "pandas", "pyarrow", "papermill"]:
    print(p, md.version(p))
import tabm, rtdl_revisiting_models
print("imports OK")
