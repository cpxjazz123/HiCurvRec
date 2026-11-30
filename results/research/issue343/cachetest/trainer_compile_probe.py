"""Prove the Stage3 trainer's compile caches persist and are reused across processes."""
import importlib.util
import os
import sys
import time

sys.path.insert(0, "stage3_T5Train")
spec = importlib.util.spec_from_file_location("trprobe", "stage3_T5Train/train_HG-Rec.py")
trainer = importlib.util.module_from_spec(spec)
sys.modules["trprobe"] = trainer
spec.loader.exec_module(trainer)
import torch

print("cache env", os.environ.get("TORCHINDUCTOR_CACHE_DIR"))
model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 8)).cuda(0)
compiled = torch.compile(model)
x = torch.randn(16, 32, device="cuda:0")
t0 = time.time()
compiled(x); torch.cuda.synchronize()
first = time.time() - t0
t0 = time.time()
compiled(x); torch.cuda.synchronize()
second = time.time() - t0
print("first_call_s", round(first, 3), "second_call_s", round(second, 3))
