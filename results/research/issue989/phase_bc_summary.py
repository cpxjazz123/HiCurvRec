"""Issue #989 B/C summary: eager vs inference compile vs infer batch 1024."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "phase_bc"
KEYS = ("n_eval", "test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10",
        "sid_sha256", "stage3_checkpoint_sha256")
runs = {mode: json.loads((ROOT / mode / "run.json").read_text())
        for mode in ("eager", "infer_compile", "batch1024")}
base = runs["eager"]
report = {"schema": "genrec.issue989.phase_bc/1", "reference": "eager",
          "checkpoint_sha256": base["metrics"]["stage3_checkpoint_sha256"],
          "sid_sha256": base["metrics"]["sid_sha256"], "modes": {}}
for mode, run in runs.items():
    compare = {key: run["metrics"].get(key) == base["metrics"].get(key) and
               run["metrics"].get(key) is not None for key in KEYS}
    report["modes"][mode] = {
        "wall_s": run["wall_s"],
        "metrics": run["metrics"],
        "equal_to_eager": compare,
        "all_equal": all(compare.values()),
        "delta_wall_s": round(run["wall_s"] - base["wall_s"], 3),
    }
(Path(__file__).resolve().parent / "PHASE_BC_SUMMARY.json").write_text(
    json.dumps(report, indent=2) + "\n")
print(json.dumps({m: {"all_equal": v["all_equal"], "wall_s": v["wall_s"],
                      "delta": v["delta_wall_s"]}
                  for m, v in report["modes"].items()}, indent=2))
