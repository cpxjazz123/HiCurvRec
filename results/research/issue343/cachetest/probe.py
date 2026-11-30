import os
import sys

mode = sys.argv[1]
root = "/fs04/ar57/wenyu/GeneRec/results/research/issue343/cachetest"
if mode == "before":
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = root + "/inductor_before"
    os.environ["TRITON_CACHE_DIR"] = root + "/triton_before"
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
import torch
if mode == "after":
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = root + "/inductor_after"
    os.environ["TRITON_CACHE_DIR"] = root + "/triton_after"
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
m = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)).cuda(0)
c = torch.compile(m)
x = torch.randn(8, 16, device="cuda:0")
c(x); c(x)
print("done", mode)
