"""Issue #878: build README_V23_ARTIFACT.md from the frozen evidence (read-only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
INDEX = REPO / "results/research/issue859/FINAL_AUDIT_INDEX.json"
TABLES = REPO / "results/research/issue857/MAIN_TABLES.json"
AE = REPO / "results/research/issue877/AE_VERIFY_REPORT.json"
CHECK = REPO / "results/research/issue876/ARTIFACT_CHECKLIST_V23.json"

ORDER = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
         ("recip", "graphrecip"), ("ffl", "graphffl")]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    index = json.loads(INDEX.read_text())
    tables = json.loads(TABLES.read_text())
    ae = json.loads(AE.read_text())
    check = json.loads(CHECK.read_text())
    hits = {key: tables["arms"][key]["stage3"]["hits"] for _, key in ORDER}
    mean = sum(hits.values()) / len(hits)
    best = max(hits.values())
    rows = []
    for motif, key in ORDER:
        arm = index["arms"][key]
        recall = tables["arms"][key]["stage3"]["recall_at_10"]
        rows.append(f"| {motif} | `stage2_RQ-VAE/{arm['arm']}` | `{arm['git_sha']}` | "
                    f"{arm['hits']} | {recall:.4f} | `r2:genrec/{arm['r2']}/` |")

    text = f"""# K_geo v23 — Artifact README

Single curvature-driven kernel for five behavioural motifs on Amazon-2018 Instruments under the
frozen Stage3 protocol (24,772 evaluation rows, 150 epochs; beam 20, seed 42). All numbers below
are read from the frozen evidence files in this repository.

## Quick verification (1 command)

```bash
python3 results/research/issue877/ae_verify_all.py
```

Expected: `{ae['totals']['suites']} suites / {ae['totals']['passed']} passed`, `AE_READY = true` (about {ae['totals']['wall_time_s']:.0f} s). The entry runs the read-only suites of issue855..876 and re-verifies the `{check['totals']['files']}`-file / {check['totals']['bytes']:,}-byte SHA-256 manifest in `results/research/issue876/ARTIFACT_CHECKLIST_V23.json`.

## Paper materials map

| material | path |
|---|---|
| Six-page paper (PDF) | `results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf` |
| Paper source (LaTeX) | `results/research/issue875/PAPER_EXPERIMENTS_WITH_FIGURES.tex` |
| Six-table appendix source | `results/research/issue870/PAPER_EXPERIMENTS_COMPLETE.tex` |
| Figures: 4 x PDF + 300-dpi PNG + captions | `results/research/issue873/` (`FIGURES_CAPTIONS.tex`, `FIGURE_DATA.json`) |
| Plot data and executive summary | `results/research/issue872/PLOT_DATA_V23.json`, `results/research/issue872/EXECUTIVE_SUMMARY_V23.md` |
| External comparison (27 rows) | `results/research/issue869/BASELINE_COMPARISON_V23.json` |
| Reference provenance (60 refs) | `results/research/issue868/REFERENCE_PROVENANCE_V23.json` |
| Overhead and zero-inference-parameter tables | `results/research/issue865/OVERHEAD_TABLE.json`, `results/research/issue865/LATEX_OVERHEAD_TABLE.tex` |
| Complete 29-item refutations | `results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex` |
| Calibration audit | `results/research/issue861/CALIBRATION_AUDIT.json` |
| Reproduction guide | `results/research/issue860/REPRODUCE_GUIDE_V23.md` |
| SHA-256 manifest (all artifacts) | `results/research/issue876/ARTIFACT_CHECKLIST_V23.json` |

## Five-motif frozen arms and R2 archive

| motif | arm | git SHA | hits@10 | R@10 | R2 |
|---|---|---|---:|---:|---|
{chr(10).join(rows)}

Five-arm mean hits@10 {mean:,.2f}, best {best:,} (wedge). The tables were verified in
`results/research/issue876/ARTIFACT_CHECKLIST_V23.json`; the AE entry above re-runs every read-only
suite and restores the tracked paper PDF after the LaTeX test so the SHA-256 manifest stays valid.
"""
    (OUT / "README_V23_ARTIFACT.md").write_text(text, encoding="utf-8")
    print(json.dumps({"rows": len(rows), "mean": round(mean, 2), "best": best,
                      "ae_suites": ae["totals"]["suites"], "ae_passed": ae["totals"]["passed"],
                      "check_files": check["totals"]["files"],
                      "sha256": sha256(OUT / "README_V23_ARTIFACT.md")}, indent=2))


if __name__ == "__main__":
    main()
