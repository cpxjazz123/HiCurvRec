"""Issue #1067: finalize Stage3 evidence from the in-run test_final + trace."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VARIANT = "TIGER_2018_graphrecip_v33fix_l3target_rq"
RUNS = sorted((ROOT / "results/stage3_T5Train" / VARIANT / "logs/Amazon_2018_Instruments").glob("*/test_final.json"),
              key=lambda p: p.stat().st_mtime)
if not RUNS:
    raise SystemExit("no test_final.json yet")
test = RUNS[-1]
run_dir = test.parent

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

final = json.loads(test.read_text())
trace = run_dir / "decode_trace.npz"
manifest = run_dir / "decode_trace_manifest.json"
receipt = run_dir / "merge_receipt.json"
record = {
    "schema": "genrec.issue1078.stage3/1",
    "issue": 1078,
    "variant": VARIANT,
    "run_dir": str(run_dir),
    "test_final": {"path": str(test), "sha256": sha(test),
                   "metrics": {k: final.get(k) for k in (
                       "n_eval", "test_recall@5", "test_recall@10",
                       "test_ndcg@5", "test_ndcg@10", "stage3_world_size",
                       "stage3_completed_epochs", "stage3_checkpoint_sha256")}},
    "decode_trace": {"path": str(trace), "sha256": sha(trace) if trace.is_file() else None,
                     "manifest": str(manifest), "manifest_sha256": sha(manifest) if manifest.is_file() else None,
                     "merge_receipt": str(receipt), "merge_sha256": sha(receipt) if receipt.is_file() else None},
    "layer_hits": {},
}
trace_data = np.load(trace)
L1 = int(trace_data["L1_survived"].sum())
L2 = int(trace_data["L2_survived"].sum())
L3 = int(trace_data["L3_survived"].sum())
full = int(trace_data["hit"].sum())
merge_obj = json.loads(receipt.read_text()) if receipt.is_file() else {}
record["layer_hits"] = {
    "n_eval": int(final["n_eval"]), "L1": L1, "L2": L2, "L3": L3, "full": full,
    "L1_first_loss": int(final["n_eval"]) - L1,
    "L2_first_loss": int(final["n_eval"]) - L2,
    "L3_first_loss": int(final["n_eval"]) - L3,
    "L2_given_L1": L2 / L1 if L1 else None,
    "L3_given_L2": L3 / L2 if L2 else None,
    "rank_mismatches": merge_obj.get("rank_mismatches"),
    "trace_rows": int(trace_data["hit"].shape[0]),
}
out = ROOT / "results/research/issue1078/STAGE3_EVIDENCE.json"
out.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
