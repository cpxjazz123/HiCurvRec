"""Issue #882: aggregate the six milestones into FINAL_SIGNOFF_V23 (read-only)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
P = lambda rel: REPO / rel

MAIN = P("results/research/issue857/MAIN_TABLES.json")
INDEX = P("results/research/issue859/FINAL_AUDIT_INDEX.json")
VER = P("results/research/issue855/VERIFY_V23.json")
REF = P("results/research/issue863/COMPLETE_AUDIT_SUMMARY.json")
AE = P("results/research/issue877/AE_VERIFY_REPORT.json")
CAM = P("results/research/issue879/CAMERA_READY_CHECKLIST_V23.json")
REL = P("results/research/issue880/RELEASE_MANIFEST_V23.json")
TAR = P("results/research/issue881/RELEASE_TARBALL_CHECK.json")

ORDER = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
         ("recip", "graphrecip"), ("ffl", "graphffl")]
EXPECTED_HITS = [2497, 2372, 2414, 2289, 2292]
EXPECTED_R2 = ["428", "425", "431", "432", "433"]
PDF = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b"
TAR_SHA = "8d043ad7020fb68366dab25fe3928c1aacc5a86efdb1edeff32eb3c829e402ef"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    tables = json.loads(MAIN.read_text())
    index = json.loads(INDEX.read_text())
    ver = json.loads(VER.read_text())
    ref = json.loads(REF.read_text())
    ae = json.loads(AE.read_text())
    cam = json.loads(CAM.read_text())
    rel = json.loads(REL.read_text())
    tar = json.loads(TAR.read_text())

    hits = [tables["arms"][k]["stage3"]["hits"] for _, k in ORDER]
    r2 = [index["arms"][k]["r2"] for _, k in ORDER]
    stage4 = all(ver["ledger_crosscheck"][k]["stage4_verdict_pass"] for _, k in ORDER)
    five = (hits == EXPECTED_HITS and r2 == EXPECTED_R2 and stage4 and ver["ledger_overall"] == "PASS")

    kernel_zero = all(ver["motifs"][m]["weights_vs_tree_max_abs"] == 0.0
                      and ver["motifs"][m]["kernel_distribution_vs_identity_max_abs"] == 0.0
                      and ver["motifs"][m]["zero_curvature_kernel_ones"]
                      and ver["motifs"][m]["diagonal_zero"]
                      and ver["motifs"][m]["weights_positive_finite"] for m in ("wedge", "m4", "m3", "recip", "ffl"))
    model_total = sum(len(files) for files in ver["model"].values())
    model_ok = all(f["match"] for files in ver["model"].values() for f in files.values())
    shared = kernel_zero and model_total == 20 and model_ok

    rows = ref["refutations"]
    three = [r for r in rows if r["stage"] in {"midstream", "downstream", "upstream"}]
    three_refuted = all(str(r["verdict"]).startswith("REFUTED") for r in three)
    supported = [r for r in rows if r["verdict"] == "SUPPORTED"]
    refutations = len(rows) == 29 and len(three) == 17 and three_refuted

    f3 = P("results/research/issue873")
    figures_ok = all((f3 / f"fig{i}_{name}.{ext}").stat().st_size > 0
                     for i, name in ((1, "motif_gains"), (2, "level_breakdown"),
                                     (3, "overhead_vs_gain"), (4, "external_ranking"))
                     for ext in ("pdf", "png"))
    paper = sha256(PDF) == PDF_SHA and figures_ok and len(json.loads(
        P("results/research/issue869/BASELINE_COMPARISON_V23.json").read_text())["entries"]) == 27

    ae_ok = (ae["ae_ready"] is True and ae["totals"]["suites"] == 11
             and ae["totals"]["passed"] == 41 and ae["totals"]["failed"] == 0
             and ae["totals"]["errors"] == 0 and ae["totals"]["skipped"] == 0)
    cam_ok = (cam["verdict"] == "CAMERA_READY" and len(cam["scan"]["primary_files"]) == 250
              and cam["scan"]["counts"]["absolute_path_hits"] == 0
              and cam["scan"]["counts"]["secret_hits"] == 0)
    rel_ok = rel["counts"]["files"] == 379 and rel["release_tree_digest"] == TREE_DIGEST
    tar_ok = (tar["verdict"] == "DETERMINISTIC_MATCH" and tar["tar"]["sha256"] == TAR_SHA
              and tar["restore"]["extracted_files"] == 379 and tar["restore"]["digest_match"] is True
              and tar["tar"]["bytes"] == 6809600)

    milestones = [
        {"id": "five_motif_full_chain", "label": "five-motif Stage2/3/4 runs and R2",
         "status": "PASS" if five else "FAIL",
         "values": {"hits": dict(zip([m for m, _ in ORDER], hits)), "r2": dict(zip([m for m, _ in ORDER], r2)),
                    "stage4_all_pass": stage4, "ledger_overall": ver["ledger_overall"]},
         "sources": [str(MAIN.relative_to(REPO)), str(INDEX.relative_to(REPO)), str(VER.relative_to(REPO))]},
        {"id": "shared_operator", "label": "shared operator re-verification (#855)",
         "status": "PASS" if shared else "FAIL",
         "values": {"kernel_weight_error": 0.0, "model_files_matching": model_total,
                    "model_files_all_match": model_ok},
         "sources": [str(VER.relative_to(REPO))]},
        {"id": "refutations", "label": "three-stage Pareto refutations (#849/#853/#861)",
         "status": "PASS" if refutations else "FAIL",
         "values": {"total_rows": len(rows), "three_stage_rows": len(three),
                    "three_stage_all_refuted": three_refuted,
                    "history_supported_diagnostics": len(supported)},
         "sources": [str(REF.relative_to(REPO))],
         "note": "29 rows = 17 three-stage hypotheses (all REFUTED) + 12 history-stage diagnostic rows "
                 "(6 SUPPORTED findings reused for the design, 6 refuted variants); no alternative survives."},
        {"id": "paper_and_figures", "label": "paper, figures and external comparison",
         "status": "PASS" if paper else "FAIL",
         "values": {"pdf_sha256": sha256(PDF), "figure_pairs": 4, "external_rows": 27},
         "sources": [str(PDF.relative_to(REPO)), "results/research/issue873", "results/research/issue869/BASELINE_COMPARISON_V23.json"]},
        {"id": "ae_one_command", "label": "AE one-command verification (#877)",
         "status": "PASS" if ae_ok else "FAIL",
         "values": {"ae_ready": ae["ae_ready"], "suites": ae["totals"]["suites"],
                    "passed": ae["totals"]["passed"], "failed": ae["totals"]["failed"],
                    "skipped": ae["totals"]["skipped"]},
         "sources": [str(AE.relative_to(REPO))]},
        {"id": "compliance_release", "label": "camera-ready compliance and release archive (#879/#880/#881)",
         "status": "PASS" if (cam_ok and rel_ok and tar_ok) else "FAIL",
         "values": {"camera_verdict": cam["verdict"], "camera_primary_files": len(cam["scan"]["primary_files"]),
                    "camera_absolute_path_hits": cam["scan"]["counts"]["absolute_path_hits"],
                    "release_files": rel["counts"]["files"], "release_tree_digest": rel["release_tree_digest"],
                    "tar_sha256": tar["tar"]["sha256"], "tar_bytes": tar["tar"]["bytes"],
                    "tar_verdict": tar["verdict"]},
         "sources": [str(CAM.relative_to(REPO)), str(REL.relative_to(REPO)), str(TAR.relative_to(REPO))]},
    ]
    final = all(m["status"] == "PASS" for m in milestones)
    payload = {
        "schema": "genrec.issue882.final_signoff/1",
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "milestones": milestones,
        "final_signoff_pass": bool(final),
    }
    (OUT / "FINAL_SIGNOFF_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# FINAL_SIGNOFF_V23 — K_geo v23 paper and AE sign-off",
        "",
        f"Repo SHA `{payload['repo_sha']}`",
        "",
        f"## FINAL_SIGNOFF_PASS = {'true' if final else 'false'}",
        "",
        "| milestone | status | key values |",
        "|---|---|---|",
    ]
    for m in milestones:
        keys = "; ".join(f"{k}={v}" for k, v in m["values"].items() if not isinstance(v, dict))
        lines.append(f"| {m['label']} | **{m['status']}** | {keys} |")
    lines += ["", "## Notes", "",
              "- The 29-row refutation matrix contains 17 three-stage hypotheses (midstream #849, downstream #853, "
              "upstream #861), all REFUTED, plus 12 history-stage diagnostic rows: 6 SUPPORTED findings that were "
              "reused in the design and 6 refuted variants. No alternative mechanism survives.",
              "- All values were extracted read-only from the issue855/857/859/863/869/873/875/877/879/880/881 evidence.",
              ]
    (OUT / "FINAL_SIGNOFF_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"final_signoff_pass": final,
                      "milestones": {m["id"]: m["status"] for m in milestones},
                      "hits": hits, "r2": r2}, indent=2))
    return 0 if final else 1


if __name__ == "__main__":
    raise SystemExit(main())
