"""Issue #1142: machine-check the retrospective numbers against frozen artifacts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "stage2_RQ-VAE").is_dir() and (p / "results").is_dir())
OUT = Path(__file__).resolve().parent
TABLE = OUT / "VARIANT_TABLE.json"
ISSUES = {"v51b": 1125, "v52": 1127, "v53": 1129, "v54": 1131,
          "v55": 1133, "v56": 1135, "v58": 1140}
CHECKS = []


def check(name: str, ok: bool, detail) -> None:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})


def close(a, b, tol=1e-7) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    table = json.loads(TABLE.read_text())
    rows = {row["variant"]: row for row in table["variants"]}
    for variant, issue in ISSUES.items():
        result = json.loads((ROOT / f"results/research/issue{issue}/STAGE3_RESULT.json").read_text())
        final = json.loads((ROOT / f"results/research/issue{issue}/TEST_FINAL.json").read_text())
        hits = result["layer_hits"]
        row = rows[variant]
        check(f"{variant}.full", close(row["full"], hits["full"]), [row["full"], hits["full"]])
        check(f"{variant}.L1", close(row["L1"], hits["L1"]), [row["L1"], hits["L1"]])
        check(f"{variant}.L2", close(row["L2"], hits["L2"]), [row["L2"], hits["L2"]])
        check(f"{variant}.L3", close(row["L3"], hits["L3"]), [row["L3"], hits["L3"]])
        check(f"{variant}.recall@10", close(row["r10"], final["test_recall@10"], 1e-7),
              [row["r10"], final["test_recall@10"]])
        check(f"{variant}.L2|L1", close(row["L2L1"], hits["L2_given_L1"], 5e-5),
              [row["L2L1"], hits["L2_given_L1"]])
        check(f"{variant}.L3|L2", close(row["L3L2"], hits["L3_given_L2"], 5e-5),
              [row["L3L2"], hits["L3_given_L2"]])
        check(f"{variant}.full_delta", row["full_delta"] == hits["full"] - table["phase1"]["full"],
              [row["full_delta"], hits["full"] - table["phase1"]["full"]])
        check(f"{variant}.L1_delta", row["L1_delta"] == hits["L1"] - table["phase1"]["L1"],
              [row["L1_delta"], hits["L1"] - table["phase1"]["L1"]])
    phase = json.loads((ROOT / "results/research/issue1129/STAGE3_RESULT.json").read_text())["phase1"]
    for key in ("full", "L1", "L2", "L3"):
        check(f"phase1.{key}", table["phase1"][key] == phase[key], [table["phase1"][key], phase[key]])
    required = [rows[v]["slope_full_over_L1"] for v in ("v51b", "v52", "v53", "v54", "v56", "v58")]
    mean = sum(required) / len(required)
    check("six_variant_slope.mean", close(table["six_variant_slope"]["mean"], mean, 1e-12),
          [table["six_variant_slope"]["mean"], mean])
    check("six_variant_slope.min", close(table["six_variant_slope"]["min"], min(required), 1e-12),
          [table["six_variant_slope"]["min"], min(required)])
    check("six_variant_slope.max", close(table["six_variant_slope"]["max"], max(required), 1e-12),
          [table["six_variant_slope"]["max"], max(required)])

    v57 = json.loads((ROOT / "results/research/issue1137/target/target_identity.json").read_text())
    check("v57.edge_degree", close(abs(v57["beta_edge_degree_spearman"]), 0.9669631706195203, 1e-12),
          abs(v57["beta_edge_degree_spearman"]))
    check("v57.degree_var", close(v57["beta_degree_term_var"], 2000.846459060884, 1e-9),
          v57["beta_degree_term_var"])
    check("v57.triangle_var", close(v57["beta_triangle_term_var"], 346.7626355990165, 1e-9),
          v57["beta_triangle_term_var"])
    check("v57.moved_fraction", close(v57["moved_fraction"], 0.7680311890838206, 1e-12),
          v57["moved_fraction"])

    v58 = json.loads((ROOT / "results/research/issue1138/target/target_identity.json").read_text())
    check("v58.beta_degree", close(v58["beta_degree_component_spearman"], 0.6811232620291583, 1e-12),
          v58["beta_degree_component_spearman"])
    check("v58.beta_zero", v58["beta_zero_components"] == 218, v58["beta_zero_components"])
    check("v58.triangle_pearson", close(v58["orth_triangle_pearson"], 0.15575870301868705, 1e-12),
          v58["orth_triangle_pearson"])
    check("v58.moved_fraction", close(v58["moved_fraction"], 0.7699805068226121, 1e-12),
          v58["moved_fraction"])

    v59 = json.loads((ROOT / "results/research/issue1141/L1_CURV_PRIOR.json").read_text())
    main, gate = v59["main"], v59["gate"]
    check("v59.eta", close(v59["eta"], 59.35965210196984, 1e-9), v59["eta"])
    check("v59.reassigned", close(main["reassigned_fraction"], 0.5151072124756335, 1e-12), main["reassigned_fraction"])
    check("v59.cut", close(main["cut_reduction"], 0.5585077331342733, 1e-12), main["cut_reduction"])
    check("v59.global_cut", close(v59["controls"]["global_shuffle"]["cut_reduction_own"], 0.5324876803503918, 1e-12),
          v59["controls"]["global_shuffle"]["cut_reduction_own"])
    check("v59.degree_cut", close(v59["controls"]["degree_matched"]["cut_reduction_own"], 0.489140170768816, 1e-12),
          v59["controls"]["degree_matched"]["cut_reduction_own"])
    check("v59.advantage", close(gate["advantage"], 0.02602005278388142, 1e-12), gate["advantage"])
    check("v59.degree_jaccard", close(gate["jaccard_degree_matched"], 0.8592788038698329, 1e-12),
          gate["jaccard_degree_matched"])
    check("v59.q75", v59["main"]["curvature_consistency"]["active_fhat_q75"] == 0.0,
          v59["main"]["curvature_consistency"]["active_fhat_q75"])
    check("v59.moved_mean_fhat", close(v59["main"]["curvature_consistency"]["moved_mean_incident_fhat"],
                                      -0.030726754521504498, 1e-12),
          v59["main"]["curvature_consistency"]["moved_mean_incident_fhat"])

    failed = [entry for entry in CHECKS if not entry["ok"]]
    payload = {"schema": "genrec.issue1142.consistency/1", "issue": 1142,
               "commit": table["commit"], "checks": len(CHECKS), "failed": len(failed),
               "pass": not failed, "failures": failed, "results": CHECKS}
    (OUT / "CONSISTENCY.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"checks": len(CHECKS), "failed": len(failed), "pass": not failed,
                      "failures": failed}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
