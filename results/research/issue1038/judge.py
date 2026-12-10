"""Headline judgement for issue #1038. Usage: judge.py <motif> <stage3 variant dir>."""
import json
import sys
from pathlib import Path

BASE = {"m3": 1778, "ffl": 1769, "wedge": 1981, "m4": 2021, "recip": 2136}
S_SINGLE = {"m3": 1808, "ffl": 1799, "wedge": 2011, "m4": 2051, "recip": 2166}
motif, variant = sys.argv[1], Path(sys.argv[2])
final = json.loads((variant / "test_final.json").read_text())
rows = int(final["n_eval"])
recall = float(final["test_recall@10"])
hits = int(round(recall * rows))
baseline = BASE[motif]
target = S_SINGLE[motif]
if hits >= target:
    verdict = "positive"
elif hits >= baseline:
    verdict = "partial"
else:
    verdict = "negative"
out = {"motif": motif, "stage3_dir": str(variant), "n_eval": rows,
       "test_recall@10": recall, "hits@10": hits,
       "phase1_baseline": baseline, "s_single": target,
       "delta_vs_baseline": hits - baseline, "delta_vs_s_single": hits - target,
       "verdict": verdict, "world_size": final.get("stage3_world_size"),
       "completed_epochs": final.get("stage3_completed_epochs"),
       "sid_sha256": final.get("sid_sha256"),
       "stage3_checkpoint_sha256": final.get("stage3_checkpoint_sha256")}
print(json.dumps(out, indent=2))
store = Path(__file__).resolve().parent / f"judge_{motif}.json"
store.write_text(json.dumps(out, indent=2) + "\n")
