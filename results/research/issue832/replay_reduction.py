"""Issue #784: independent per-user reduction + SID-chain cross-check (reuses tools/iteration)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.iteration import analysis, identity  # noqa: E402

ARM = "TIGER_2018_graphwedge_geokernel_v21_rq"
LOGS = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
gen = sorted((p for p in LOGS.iterdir() if (p / "test_final.json").is_file()),
             key=lambda p: p.stat().st_mtime)[-1]
block = identity.identity(gen)
pred = block["predictions"]
n = block["metrics"]["n_eval"]
reduced = analysis.reduce_predictions(pred, n)
hits10 = int(round(reduced["test_recall@10"] * n))
reduction = {
    "source": str(gen / "predictions"),
    "files": [Path(p).name for p in pred],
    "reduction": reduced,
    "hits10": hits10,
    "test_final": {k: block["metrics"][k] for k in
                   ("test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10")},
    "match": all(abs(reduced[k] - block["metrics"][k]) < 1e-10 for k in
                 ("test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10")),
}
(ROOT / "results/research/issue786/REPLAY_REDUCTION.json").write_text(
    json.dumps(reduction, indent=2) + "\n")

# The §63 canonical record carries the flat catalogue fields; the public analyzer also reports
# the same quantities under its own names, so compare them explicitly instead of relying on the
# replay writer's nested-key lookup.
out = analysis.analyse(block)
chain = out["sid_chain"]
record_path = (ROOT / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" /
               (block["sid"]["sha256"] + ".json"))
record = json.loads(record_path.read_text())
checks = {
    "distinct_l3_triples": (record["distinct_trigrams"], chain["distinct_triples"]),
    "distinct_l2_prefixes": (record["distinct_l2_prefixes"], chain["distinct_L2"]),
    "l3_collision": (record["l3_collision"], chain["collision"]),
    "l3_refinement_gain_bits": (record["l3_refinement_gain_bits"], chain["H_L3_given_L1L2"]),
}
report = {"schema": "genrec.issue786.sid_chain_check/1", "generation": gen.name,
          "record_sha256": identity.sha256(record_path),
          "checks": [{"field": k, "record": a, "recomputed": b,
                      "status": "PASS" if abs(float(a) - float(b)) <= 1e-9 else "FAIL"}
                     for k, (a, b) in checks.items()]}
report["status"] = "PASS" if all(row["status"] == "PASS" for row in report["checks"]) else "FAIL"
(ROOT / "results/research/issue786/SID_CHAIN_CHECK.json").write_text(
    json.dumps(report, indent=2) + "\n")
print(json.dumps({"generation": gen.name, "hits10": hits10, **reduced,
                  "reduction_match": reduction["match"], "sid_chain": report["status"]}, indent=1))
