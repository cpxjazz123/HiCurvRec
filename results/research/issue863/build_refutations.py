"""Issue #863: complete three-stage refutation appendix (read-only, no training)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]
ISSUES = {"830": "history", "834": "history", "839": "history",
          "849": "midstream", "853": "downstream", "861": "upstream"}
CAL = {
    "wedge": ("issue572", "motif_wedge_curvdiff_coords.npz"),
    "m4": ("issue553", "motif_m4_curvdiff_coords.npz"),
    "m3": ("issue572", "motif_tri_curvdiff2_coords.npz"),
    "recip": ("issue729", "motif_recip_mixed_coords.npz"),
    "ffl": ("issue600", "motif_ffl_curvdiff_coords.npz"),
}


def esc(text):
    out = str(text)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        out = out.replace(a, b)
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    rows = []
    for issue, stage in ISSUES.items():
        d = json.loads((REPO / f"results/research/issue{issue}/HYPOTHESES.json").read_text())
        for key, val in d.items():
            if isinstance(val, dict) and "result" in val:
                rows.append((stage, issue, key, val["result"], str(val.get("evidence", ""))[:170]))
    audit = json.loads((REPO / "results/research/issue861/CALIBRATION_AUDIT.json").read_text())
    cal_stats = {}
    for m in MOTIFS:
        d1, name = CAL[m]
        z = np.load(REPO / f"results/research/{d1}/{name}", allow_pickle=False)
        cal_stats[m] = {
            "spearman": float(z["audit_spearman"]),
            "log_distortion": float(z["audit_log_distortion"]),
            "eff_ranks": [b["effective_rank"] for b in audit["motifs"][m]["per_block"]],
        }
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
             r"\begin{tabular}{@{}llllp{7.4cm}@{}}", r"\toprule",
             r"Stage & Issue & Hypothesis & Verdict & Evidence \\", r"\midrule"]
    for stage, issue, key, result, evidence in rows:
        lines.append(f"{esc(stage)} & \\#{issue} & {esc(key)} & {esc(result)} & {esc(evidence)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Complete three-stage refutation appendix: upstream calibration inputs "
              r"(\#861), midstream operator/diffusion (\#849), downstream RQ-VAE alignment (\#853), "
              r"and the kernel-evolution boundary (\#830/\#834/\#839).}",
              r"\label{tab:refutations-complete}", r"\end{table*}", ""]
    lines += [r"\begin{table}[t]", r"\centering", r"\small",
              r"\begin{tabular}{@{}lrrl@{}}", r"\toprule",
              r"Motif & Spearman & log distortion & block effective ranks (4) \\", r"\midrule"]
    for m in MOTIFS:
        s = cal_stats[m]
        ranks = "/".join(f"{x:.2f}" for x in s["eff_ranks"])
        lines.append(f"{m} & {s['spearman']:.4f} & {s['log_distortion']:.4f} & {ranks} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Upstream calibration fidelity (\#861): graph-distance Spearman, log distortion "
              r"and per-block effective ranks. No block is collapsed.}",
              r"\label{tab:calibration}", r"\end{table}", ""]
    (OUT / "LATEX_COMPLETE_REFUTATIONS.tex").write_text("\n".join(lines), encoding="utf-8")

    deliverables = []
    for issue in ("855", "857", "858", "859", "860", "861"):
        root = REPO / f"results/research/issue{issue}"
        for path in sorted(root.rglob("*")):
            if path.is_file():
                deliverables.append({"issue": issue, "path": str(path.relative_to(REPO)),
                                     "sha256": sha(path), "bytes": path.stat().st_size})
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    summary = {"schema": "genrec.issue863.complete_audit/1", "repo_sha": head,
               "stages": {"upstream": ["861"], "midstream": ["849"], "downstream": ["853"],
                          "history": ["830", "834", "839"]},
               "refutations": [{"stage": s, "issue": i, "hypothesis": k, "verdict": r}
                               for s, i, k, r, _ in rows],
               "calibration": cal_stats,
               "deliverables": deliverables}
    (OUT / "COMPLETE_AUDIT_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                                     encoding="utf-8")
    print(json.dumps({"refutations": len(rows), "deliverables": len(deliverables)}, indent=2))


if __name__ == "__main__":
    main()
