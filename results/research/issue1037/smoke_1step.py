"""Issue #1037: one optimizer step through main() on synthetic data, with the last
incomplete accumulation group flushed. Usage: smoke_1step.py <tree> <cpu|cuda>."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

tree = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
out = Path(__file__).resolve().parent / f"smoke_{mode}"
sys.path.insert(0, str(tree))
import train_rqvae as T  # noqa: E402

items = 600
dim = 16
rng = np.random.default_rng(7)
emb = rng.standard_normal((items, dim)).astype(np.float32)
out.mkdir(parents=True, exist_ok=True)
target_path = out / "smoke_target.npz"
np.savez(target_path, placeholder=np.zeros(1))
identity = out / "results" / "research" / "issue1036"
identity.mkdir(parents=True, exist_ok=True)
(identity / f"{tree.name.split('graph')[1].split('_')[0]}_u1b_identity.json").write_text(
    json.dumps({"target_sha256": T._sha256_file(target_path)}))

class FakeTarget:
    seed = T.GRAPH_SEED
    rank = T.GRAPH_COORD_DIM
    coverage = 0.9
    digest = "smoke"
    def __init__(self, path):
        self.path = Path(path)
    def tensors(self, device):
        import torch
        return (torch.from_numpy(rng.standard_normal((items, T.GRAPH_COORD_DIM)).astype(np.float32)).to(device),
                torch.ones(items, dtype=torch.bool, device=device))

events = []
real_record = T._record
def record(rank, event, **fields):
    events.append({"event": event, **fields})
    return real_record(rank, event, **fields)

T.REPO_ROOT = out
T.RESULT_DIR = out / "results" / "stage2_RQ-VAE" / T.ARM_NAME
T.EMBEDDING_FILE = out / "unused.npy"
T.TRAIN_FILE = out / "unused.parquet"
T.OUTPUT_SID = T.RESULT_DIR / "sids_for_hgrec.npy"
T.OUTPUT_JSON = T.RESULT_DIR / "item_sids.json"
T.CHECKPOINT = T.RESULT_DIR / "rqvae_best.pth"
T.LOG_DIR = T.RESULT_DIR / "logs"
T.METRICS_PATH = T.LOG_DIR / "training_metrics.jsonl"
for _name in ("MOTIF_TARGET", "FFL_TARGET", "WEDGE_TARGET", "RECIP_TARGET"):
    if hasattr(T, _name):
        setattr(T, _name, target_path)
T.GraphTarget = FakeTarget
import importlib
for _modname in ("graphcoord", "graphffl", "graphwedge", "graphrecip"):
    try:
        _mod = importlib.import_module(_modname)
    except Exception:
        continue
    for _attr in dir(_mod):
        if _attr.endswith("Target"):
            setattr(_mod, _attr, FakeTarget)
T.load_embeddings = lambda path: emb
T.maybe_apply_pca = lambda values, pca_dim, seed: values
T.pd.read_parquet = lambda path: pd.DataFrame({"target": np.arange(items, dtype=np.int64)})
T.resolve_single_gpu = lambda: True
T.set_seed = lambda seed: None
T._record = record
T.NUM_WORKERS = 0
T.EPOCHS = 1
T.BATCH_SIZE_PER_RANK = 256
T.GLOBAL_BATCH_SIZE = 1024
T.WARMUP_EPOCHS = 0
T.RAMP_START_EPOCH = 0
T.EVAL_INTERVAL = 1
if mode == "cpu":
    T.torch.cuda.is_available = lambda: False

T.main()
start = next(e for e in events if e["event"] == "train_start")
train = next(e for e in events if e["event"] == "train")
summary = {
    "mode": mode,
    "accumulation": start["gradient_accumulation_steps"],
    "global_batch": start["global_batch_size"],
    "optimizer_steps": train["optimizer_steps"],
    "loss": train["loss"],
    "epoch": train["epoch"],
}
assert summary["accumulation"] == 4, summary
assert summary["global_batch"] == 1024, summary
assert summary["optimizer_steps"] == 1, summary
print("SMOKE_OK " + json.dumps(summary))
