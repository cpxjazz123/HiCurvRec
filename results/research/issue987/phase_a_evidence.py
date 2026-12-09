"""Issue #987 Phase A evidence: model/*.py zero diff and 10-epoch bitwise matrix."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCES = {
    "TIGER_2018_base_rq_deterministic_calib_rq":
        ROOT / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_base_rq" / "model",
    "TIGER_2018_graphm4_geokernel_v32_rq":
        ROOT / "stage2_RQ-VAE" / "graphcoord" / "TIGER_2018_graphm4_rq" / "model",
    "TIGER_2018_graphffl_geokernel_v40_rq":
        ROOT / "stage2_RQ-VAE" / "graphcoord" / "TIGER_2018_graphffl_rq" / "model",
}
TREES = tuple(SOURCES)
KEYS = ("first_batch_sha", "init_sha", "epoch_loss_sha", "sid_sha")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def main():
    report = {"schema": "genrec.issue987.phase_a/1", "issue": 987,
              "epochs": 10, "seed": 42, "trees": {}}
    for tree in TREES:
        source = SOURCES[tree]
        source_hashes = {p.name: sha(p) for p in sorted(source.glob("*.py"))}
        node = {"model_zero_diff_vs_source": None, "source": str(source),
                "source_files": source_hashes, "files": {}, "runs": []}
        model = ROOT / "stage2_RQ-VAE" / tree / "model"
        hashes = {p.name: sha(p) for p in sorted(model.glob("*.py"))}
        node["files"] = hashes
        node["model_zero_diff_vs_source"] = hashes == source_hashes and bool(source_hashes)
        for index in (1, 2):
            run_dir = OUT / "phase_a" / tree / f"run{index}"
            run_json = run_dir / "run.json"
            block = json.loads(run_json.read_text()) if run_json.is_file() else {}
            metrics = run_dir / "logs" / "training_metrics.jsonl"
            node["runs"].append({
                "run": index,
                "run_json": str(run_json) if run_json.is_file() else None,
                "block": block,
                "metrics_bytes": metrics.stat().st_size if metrics.is_file() else None,
            })
        first, second = (node["runs"][0]["block"], node["runs"][1]["block"])
        node["compare"] = {key: first.get(key) is not None and first.get(key) == second.get(key)
                           for key in KEYS}
        node["bitwise_identical"] = all(node["compare"].values())
        node["wall_s"] = [first.get("wall_s"), second.get("wall_s")]
        report["trees"][tree] = node
    report["all_bitwise_identical"] = all(
        node["bitwise_identical"] for node in report["trees"].values())
    report["all_model_zero_diff"] = all(
        node["model_zero_diff_vs_source"] for node in report["trees"].values())
    (OUT / "PHASE_A_EVIDENCE.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({t: {"bitwise": n["bitwise_identical"],
                          "model_zero_diff": n["model_zero_diff_vs_source"],
                          "wall_s": n["wall_s"]}
                      for t, n in report["trees"].items()}, indent=2))
    print("all:", report["all_bitwise_identical"])


if __name__ == "__main__":
    main()
