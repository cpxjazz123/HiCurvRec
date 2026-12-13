"""Issue #1153: extract the COUNT_ONLY Stage3 result and layer deltas (no replay)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VARIANT = "TIGER_2018_graphrecip_v60_shape_rq"
PHASE1 = {"full": 2136, "L1": 11604, "L2_given_L1": 0.3216, "L3_given_L2": 0.7471}
SSINGLE = 2166


def newest_test_final() -> Path:
    candidates = sorted((ROOT / "results/stage3_T5Train" / VARIANT / "logs").glob("*/*/test_final.json"))
    if not candidates:
        raise SystemExit("no test_final.json")
    return candidates[-1]


def main() -> None:
    path = newest_test_final()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("stage3_count_only"):
        raise SystemExit("refusing: test_final is not COUNT_ONLY")
    layers = payload["layer_hits"]
    n_eval = int(payload["n_eval"])
    hits = int(round(float(payload["test_recall@10"]) * n_eval))
    result = {
        "schema": "genrec.issue1153.stage3_result/1",
        "variant": VARIANT,
        "test_final": str(path),
        "test_final_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "stage3_count_only": True,
        "n_eval": n_eval,
        "recall5": payload["test_recall@5"],
        "recall10": payload["test_recall@10"],
        "ndcg5": payload["test_ndcg@5"],
        "ndcg10": payload["test_ndcg@10"],
        "hits_at_10": hits,
        "layer_hits": layers,
        "delta_full_vs_phase1": hits - PHASE1["full"],
        "delta_full_vs_s_single": hits - SSINGLE,
        "delta_L1_vs_phase1": int(layers["L1"]) - PHASE1["L1"],
        "delta_L2_given_L1_vs_phase1": float(layers["L2_given_L1"]) - PHASE1["L2_given_L1"],
        "delta_L3_given_L2_vs_phase1": float(layers["L3_given_L2"]) - PHASE1["L3_given_L2"],
        "stage3_checkpoint_sha256": payload.get("stage3_checkpoint_sha256"),
        "stage3_world_size": payload.get("stage3_world_size"),
        "trace_artifacts": sorted(
            str(p.relative_to(ROOT)) for p in (path.parent.parent.parent).rglob("decode_trace*")
            if p.exists()
        ),
    }
    out = ROOT / "results/research/issue1153/STAGE3_RESULT.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Issue #1153 Stage3 count-only result",
        "",
        f"- variant: `{VARIANT}`",
        f"- test_final: `{path}`",
        f"- n_eval: {n_eval}",
        f"- hits@10: **{hits}** (Phase 1 {PHASE1['full']}, Δ {hits-PHASE1['full']:+d}; S_single {SSINGLE}, Δ {hits-SSINGLE:+d})",
        f"- R@5/R@10: {payload['test_recall@5']:.6f} / {payload['test_recall@10']:.6f}",
        f"- L1 hits: {layers['L1']} (Phase 1 {PHASE1['L1']}, Δ {int(layers['L1'])-PHASE1['L1']:+d})",
        f"- L2|L1: {layers['L2_given_L1']:.6f} (Phase 1 {PHASE1['L2_given_L1']:.4f})",
        f"- L3|L2: {layers['L3_given_L2']:.6f} (Phase 1 {PHASE1['L3_given_L2']:.4f})",
        f"- full: {layers['full']}",
        f"- checkpoint: `{result['stage3_checkpoint_sha256']}`",
        f"- count_only: true; trace artifacts: {result['trace_artifacts'] or 'none'}",
    ]
    (ROOT / "results/research/issue1153/STAGE3_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
