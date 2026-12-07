"""Issue #872: build PLOT_DATA_V23.json from the four frozen JSON evidence files (read-only)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

MAIN = REPO / "results/research/issue857/MAIN_TABLES.json"
OVERHEAD = REPO / "results/research/issue865/OVERHEAD_TABLE.json"
PROV = REPO / "results/research/issue868/REFERENCE_PROVENANCE_V23.json"
COMPARE = REPO / "results/research/issue869/BASELINE_COMPARISON_V23.json"

# paper order and the MAIN_TABLES key for each motif
MOTIFS = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
          ("recip", "graphrecip"), ("ffl", "graphffl")]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    tables = json.loads(MAIN.read_text())
    overhead = json.loads(OVERHEAD.read_text())
    prov = json.loads(PROV.read_text())
    compare = json.loads(COMPARE.read_text())
    refs = {(r["motif"], r["key"]): r for r in prov["references"]}
    base_ref = {(r["motif"], r["key"]): r for r in prov["references"] if r["key"] == "base_rq"}

    series_a = []
    series_b = []
    series_c = []
    for motif, key in MOTIFS:
        arm = tables["arms"][key]
        st3 = arm["stage3"]
        b = arm["baseline"]
        series_a.append({
            "motif": motif,
            "arm": arm["arm"],
            "groups": [
                {"group": "K_geo v23", "hits": st3["hits"], "recall_at_10": st3["recall_at_10"],
                 "ndcg_at_10": st3["test_final_ndcg@10"],
                 "source": f"issue857:arms.{key}.stage3"},
                {"group": "frozen Euclidean baseline", "hits": b["mean"], "recall_at_10": None,
                 "ndcg_at_10": None, "name": b["name"], "seeds": b["seeds"],
                 "source": f"issue857:arms.{key}.baseline.mean",
                 "missing": "aggregate baseline records hits only (no R@10/NDCG@10 in the named sources)"},
                {"group": "Stage-1", "hits": arm["stage1"]["hits"], "recall_at_10": None,
                 "ndcg_at_10": None, "name": arm["stage1"]["name"],
                 "source": f"issue857:arms.{key}.stage1.hits",
                 "missing": "Stage-1 reference records hits only"},
                {"group": "base_rq", "hits": arm["references"]["base_rq"]["hits"],
                 "recall_at_10": refs[(motif, "base_rq")]["recall_at_10"], "ndcg_at_10": None,
                 "source": f"issue857:arms.{key}.references.base_rq + issue868:references[{motif},base_rq]",
                 "missing": "base_rq reference records hits and R@10 only"},
            ],
        })
        series_b.append({
            "motif": motif,
            "conditional_L2_given_L1": st3["conditional_L2_given_L1"],
            "conditional_L3_given_L2": st3["conditional_L3_given_L2"],
            "first_loss": dict(st3["first_loss"]),
            "source": f"issue857:arms.{key}.stage3",
        })
        bench = overhead["benchmark"][motif]
        series_c.append({
            "motif": motif,
            "kernel_s": bench["t_kernel_s"],
            "svd_s": bench["t_target_s"],
            "total_s": bench["t_total_s"],
            "zero_curvature_s": bench["t_euclid_s"],
            "edges": bench["edges"],
            "valid_items": bench["valid"],
            "hits": st3["hits"],
            "delta_hits_vs_baseline": b["delta_hits"],
            "source": f"issue865:benchmark.{motif} + issue857:arms.{key}.baseline.delta_hits",
        })

    entries = compare["entries"]
    v23 = [e for e in entries if e["group"] == "k_geo_v23"]
    external = sorted((e for e in entries if e["group"] == "external"), key=lambda e: e["hits"], reverse=True)
    series_d = {
        "base_rq": compare["base_rq_hits"],
        "v23_mean": compare["v23_mean_hits"],
        "v23_best": compare["v23_best_hits"],
        "v23_arms": [{"method": e["method"], "arm": e["arm"], "hits": e["hits"]} for e in v23],
        "external_arms": [{"method": e["method"], "arm": e["arm"], "hits": e["hits"]} for e in external],
        "source": "issue869:BASELINE_COMPARISON_V23.json",
    }

    payload = {
        "schema": "genrec.issue872.plot_data/1",
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "sources": {
            "issue857": {"path": str(MAIN.relative_to(REPO)), "sha256": sha256(MAIN)},
            "issue865": {"path": str(OVERHEAD.relative_to(REPO)), "sha256": sha256(OVERHEAD)},
            "issue868": {"path": str(PROV.relative_to(REPO)), "sha256": sha256(PROV)},
            "issue869": {"path": str(COMPARE.relative_to(REPO)), "sha256": sha256(COMPARE)},
        },
        "series": {"A": series_a, "B": series_b, "C": series_c, "D": series_d},
    }
    (OUT / "PLOT_DATA_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"schema": payload["schema"], "repo_sha": payload["repo_sha"],
                      "A": len(series_a), "B": len(series_b), "C": len(series_c),
                      "D_v23": len(v23), "D_external": len(external)}, indent=2))


if __name__ == "__main__":
    main()
