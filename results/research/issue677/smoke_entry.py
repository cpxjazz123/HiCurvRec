"""Issue #677 real-entry smoke: one full epoch through the modified trainer."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq"
OUT = Path(__file__).resolve().parent / "smoke"
os.environ["GENREC_SINGLE_GPU"] = "1"
sys.path.insert(0, str(TREE))
import train_rqvae as t

t.EPOCHS = 1
t.RESULT_DIR = OUT
t.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
t.OUTPUT_JSON = OUT / "item_sids.json"
t.CHECKPOINT = OUT / "rqvae_best.pth"
t.LOG_DIR = OUT / "logs"
if hasattr(t, "METRICS_PATH"):
    t.METRICS_PATH = t.LOG_DIR / "training_metrics.jsonl"
if hasattr(t, "EXPORT_MANIFEST"):
    t.EXPORT_MANIFEST = OUT / "export_manifest.json"
OUT.mkdir(parents=True, exist_ok=True)
t.main()
