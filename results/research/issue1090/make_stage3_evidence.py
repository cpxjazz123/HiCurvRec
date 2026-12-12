"""Issue #1087: read count-only Stage3 output and freeze Stage2 evidence."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VARIANT = "TIGER_2018_graphm4_v2_l3residual_rq"
RUNS = sorted((ROOT / "results/stage3_T5Train" / VARIANT / "logs/Amazon_2018_Instruments").glob("*/test_final.json"),
              key=lambda p: p.stat().st_mtime)
if not RUNS:
    raise SystemExit("no test_final.json yet")
test = RUNS[-1]
run_dir = test.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
final = json.loads(test.read_text())
ev = {
    "schema": "genrec.issue1090.stage3/1",
    "issue": 1090,
    "variant": VARIANT,
    "run_dir": str(run_dir),
    "test_final": {"path": str(test), "sha256": sha(test)},
    "count_only": bool(final.get("stage3_count_only")),
    "metrics": {k: final.get(k) for k in (
        "n_eval", "test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10",
        "stage3_world_size", "stage3_completed_epochs", "stage3_checkpoint_sha256")},
    "layer_hits": final.get("layer_hits"),
    "predictions": final.get("predictions"),
}
if ev["layer_hits"] is None:
    raise SystemExit("count-only test_final has no layer_hits")
(ROOT / "results/research/issue1090/STAGE3_EVIDENCE.json").write_text(json.dumps(ev, indent=2) + "\n")
print(json.dumps(ev, indent=2))
