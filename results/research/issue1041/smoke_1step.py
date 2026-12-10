"""Issue #1041: one epoch through main() with accumulation on CPU or one GPU.

Confirms the CALK weighted loss is active (non-degenerate weights) and that an
optimizer step is reached, without writing formal results.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
out = Path(__file__).resolve().parent / f"smoke_{tree.name}_{mode}"
sys.path.insert(0, str(tree))
import train_rqvae as T  # noqa: E402
import calk  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
T.RESULT_DIR = out / "results" / "stage2_RQ-VAE" / T.ARM_NAME
T.OUTPUT_SID = T.RESULT_DIR / "sids_for_hgrec.npy"
T.OUTPUT_JSON = T.RESULT_DIR / "item_sids.json"
T.CHECKPOINT = T.RESULT_DIR / "rqvae_best.pth"
T.LOG_DIR = T.RESULT_DIR / "logs"
T.METRICS_PATH = T.LOG_DIR / "training_metrics.jsonl"
T.EPOCHS = 1
T.RAMP_START_EPOCH = 0
T.EVAL_INTERVAL = 1
T.NUM_WORKERS = 0
T.resolve_single_gpu = lambda: True
T.set_seed = lambda seed: None
if mode == "cpu":
    T.torch.cuda.is_available = lambda: False

stats = {"weighted_calls": 0, "weighted_rows": 0, "optimizer_steps": 0}
real_weighted = calk.weighted_graph_coordinate_loss
def weighted(head, quantized, target, valid, row_weights=None, **kwargs):
    stats["weighted_calls"] += 1
    if row_weights is not None:
        stats["weighted_rows"] += int(valid.sum())
    return real_weighted(head, quantized, target, valid, row_weights, **kwargs)
calk.weighted_graph_coordinate_loss = weighted

real_step = T.torch.optim.AdamW.step
def step(self, *args, **kwargs):
    stats["optimizer_steps"] += 1
    return real_step(self, *args, **kwargs)
T.torch.optim.AdamW.step = step

events = []
real_record = T._record
def record(rank, event, **fields):
    events.append({"event": event, **fields})
    return real_record(rank, event, **fields)
T._record = record

T.main()
start = next(e for e in events if e["event"] == "train_start")
train = next(e for e in events if e["event"] == "train")
summary = {"mode": mode, "tree": tree.name, **stats,
           "accumulation": start["gradient_accumulation_steps"],
           "global_batch": start["global_batch_size"],
           "graph_loss": train["graph_loss"], "graph_weight": train["graph_weight"],
           "epoch": train["epoch"]}
assert summary["accumulation"] == 4, summary
assert summary["global_batch"] == 4096, summary
assert stats["weighted_calls"] > 0, summary
assert stats["weighted_rows"] > 0, summary
assert stats["optimizer_steps"] == 3, summary
assert train["optimizer_steps"] == 3, summary
assert train["graph_loss"] > 0.0, summary
print("SMOKE_OK " + json.dumps(summary))
