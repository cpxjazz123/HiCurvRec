"""Issue #859: paper section draft + final audit index (read-only, no training)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
P855 = REPO / "results/research/issue855"
P857 = REPO / "results/research/issue857"
P858 = REPO / "results/research/issue858"
MOTIFS = ["graphwedge", "graphm4", "graphm3", "graphrecip", "graphffl"]
LABEL = {"graphwedge": "wedge", "graphm4": "m4", "graphm3": "m3",
         "graphrecip": "recip", "graphffl": "ffl"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draft(tables, verify):
    arms = tables["arms"]
    lines = ["# PAPER SECTION DRAFT — K_geo v23 (method, results, boundary analysis)",
             "",
             "*Generated from the frozen evidence in issues 855/857/858; every number below is machine-readable "
             "in `MAIN_TABLES.json`, `FORMULA_PARAMS.json` and `VERIFY_V23.json`.*",
             "",
             "## 1. Method",
             "",
             "We place a single curvature-driven kernel on the motif adjacency `A` of each of the five motifs; the "
             "operator is shared across motifs and differs only through the frozen manifold calibration.",
             "With `D = diag(row-sum(A))`, the normalised operator is `S = D^{-1/2} A D^{-1/2}` for the four "
             "undirected motifs and `S = D^{-1/2} A` for the directed FFL motif; the diffusion matrix is "
             "`G = S + 0.5 S^2` with an explicit zero diagonal. Four block distances `b_k` (8-dimensional "
             "hyperbolic/spherical blocks) and their medians `sigma_k` define the score",
             "",
             "```",
             "alpha = rho exp(-(rho-1)^2),  rho = sum(-c)_+ / sum|c|",
             "gate  = 1 - exp(-max(rho-1,0)^2)",
             "w     = clip((std|c|/mean|c| - 0.265)/0.02, 0, 1)",
             "s_abs    = 1 - (||b||/scale)^2,  scale = (1-alpha) q50 + alpha q25   # of ||b||",
             "s_global = 1 - mean((b/sigma)^2)",
             "w_local  = (1-alpha) c/sum|c| + alpha |c|/sum|c|",
             "score    = 2(1-gate)(1-w) s_abs + 0.5 s_global + [(1-w)(0.2+0.8 gate)+w] s_local",
             "```",
             "",
             "The amplitude uses alpha-weighted centring, the balanced cap `0.40509366/gain`, and the frozen "
             "asymmetric envelope; the kernel is `K = exp(gain * clip(||c||/||c_ref||,0,1) * amp)`. "
             "Three properties are enforced: (i) zero curvature returns `K ≡ 1` exactly; (ii) `K` is positive and "
             "finite with explicit zero diagonals and symmetric undirected weights; (iii) there is no motif branch, "
             "no lookup table and no `K_- * K_+` product.",
             "",
             "The single shared implementation reproduces every arm's kernel weights bit-identically "
             f"(max abs error {verify['motifs']['wedge']['weights_vs_tree_max_abs']:.1f}) and every frozen kernel "
             "distribution exactly; the rebuilt coordinates match the frozen targets with Procrustes "
             f"{min(verify['motifs'][m]['procrustes_vs_frozen'] for m in verify['motifs']):.2e}–"
             f"{max(verify['motifs'][m]['procrustes_vs_frozen'] for m in verify['motifs']):.2e}.",
             "",
             "## 2. Main results",
             "",
             "| motif | baseline | Δ | Stage-1 | Δ | base_rq Δ | R2 163 Δ | R2 123 Δ | hits@10 | R@10 | R@5 | NDCG@10 | win/loss |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m in MOTIFS:
        e = arms[m]
        b = e["baseline"]
        base = f"{b['mean']:.2f}" if b["seeds"] else f"{b['hits']}"
        refs = e["references"]
        base_key = {"graphwedge": "baseline_ref_501", "graphm4": "m4_495_baseline",
                    "graphm3": "baseline_seed_a_653", "graphrecip": "baseline_seed_a_719",
                    "graphffl": "ffl_700_r1"}[m]
        p = e["paired"][base_key]
        lines.append(
            f"| {LABEL[m]} | {base} | {b['delta_hits']:+.2f} | {e['stage1']['hits']} | "
            f"{e['stage1']['delta_hits']:+d} | {refs['base_rq']['delta_hits']:+d} | "
            f"{refs['r2_163_graphcoord']['delta_hits']:+d} | {refs['r2_123_beh']['delta_hits']:+d} | "
            f"{e['stage3']['hits']} | {e['stage3']['recall_at_10']:.6f} | "
            f"{e['stage3']['test_final_recall@5']:.6f} | {e['stage3']['test_final_ndcg@10']:.6f} | "
            f"{p['gained_rows']}/{p['lost_rows']} |")
    lines += ["",
              "All five arms beat their frozen Euclidean baselines "
              f"({arms['graphwedge']['baseline']['delta_hits']:+.0f}, {arms['graphm4']['baseline']['delta_hits']:+.0f}, "
              f"{arms['graphm3']['baseline']['delta_hits']:+.2f}, {arms['graphrecip']['baseline']['delta_hits']:+.2f}, "
              f"{arms['graphffl']['baseline']['delta_hits']:+.2f} hits for wedge/m4/m3/recip/ffl) and were audited "
              "PASS with `archive_ready=true` before the six-piece R2 upload; the 20 `model/*.py` files are "
              "byte-identical to their graphcoord baselines.",
              "",
              "The first-loss decomposition shows where the gains sit: deep structure is uniformly strong "
              "(L3|L2 0.647–0.812) while the L1 first-loss stays between 12,292 and 13,600 across motifs, i.e. the "
              "bottleneck is motif-invariant and does not track the target geometry.",
              "",
              "## 3. Pareto and alignment analysis",
              "",
              "The operator side was refined through #830 (legal frontier v21), #834 (signed local block weights, "
              "v22) and #839 (balanced-branch centring, v23); #849 then tested the remaining operator space and "
              "refuted all five hypotheses — a single SECOND_ORDER cannot improve all five motifs, row/one-sided "
              "normalisation collapses L1 separation by 30–83%, whitening is an algebraic identity, and target-space "
              "L1 separability does not predict the Stage3 L1 first-loss.",
              "",
              "#853 audited the RQ-VAE alignment side on the frozen checkpoints and refuted H1–H6: the graph "
              "gradient on the encoder is 12.7–69.7× the reconstruction gradient (0.25–1.39× after the frozen "
              "weight and ramp) and conflicts with it (cosine −0.36…−0.96); the STE detaches every codebook "
              "(exactly zero graph gradient); the L1 prefix already carries 76–93% of the cumulative target R²; "
              "and a model-free prefix loss has zero encoder gradient. Consequently v23 is the legal Pareto "
              "frontier under the three hard constraints, and the L1 bottleneck lies outside the frozen mechanism "
              "surface.",
              "",
              "## 4. Reproducibility statement",
              "",
              "One shared implementation (`issue855/verify_reference.py`) reproduces the five frozen targets; "
              "all five Stage2/Stage3/Stage4 chains and R2 archives are cross-checked in "
              "`issue855/LEDGER_CROSSCHECK.json` (`PASS`), the paper tables are rendered and numerically "
              "proofread in `issue858` (4 tests), and the complete index is `issue859/FINAL_AUDIT_INDEX.json`.",
              ""]
    (OUT / "PAPER_SECTION_DRAFT.md").write_text("\n".join(lines), encoding="utf-8")


def index(tables, verify):
    deliverables = []
    for root, tag in ((P855, "issue855"), (P857, "issue857"), (P858, "issue858")):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                deliverables.append({
                    "issue": tag,
                    "path": str(path.relative_to(REPO)),
                    "sha256": sha(path),
                    "bytes": path.stat().st_size,
                })
    arms = {}
    for m in MOTIFS:
        e = tables["arms"][m]
        arms[m] = {
            "arm": e["arm"], "git_sha": e["git_sha"], "sid_sha256": e["sid_sha256"],
            "target_sha256": e["target_sha256"],
            "stage3_checkpoint_sha256": e["stage3_checkpoint_sha256"],
            "stage4_audit": e["stage4_audit"], "r2": e["r2"],
            "hits": e["stage3"]["hits"],
        }
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    out = {"schema": "genrec.issue859.final_audit_index/1",
           "repo_sha": head,
           "arms": arms,
           "deliverables": deliverables,
           "upstream": {
               "issue855": {"verify": "results/research/issue855/VERIFY_V23.json",
                            "ledger": "results/research/issue855/LEDGER_CROSSCHECK.json"},
               "issue857": {"tables": "results/research/issue857/MAIN_TABLES.json",
                            "formula": "results/research/issue857/FORMULA_AND_REFUTATIONS.md",
                            "params": "results/research/issue857/FORMULA_PARAMS.json"},
               "issue858": {"main_table": "results/research/issue858/LATEX_MAIN_TABLE.tex",
                            "stage2": "results/research/issue858/LATEX_STAGE2_DIAGNOSTICS.tex",
                            "refutations": "results/research/issue858/LATEX_REFUTATION_MATRIX.tex",
                            "formula": "results/research/issue858/LATEX_FORMULA_BLOCK.tex"},
           }}
    (OUT / "FINAL_AUDIT_INDEX.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    tables = json.loads((P857 / "MAIN_TABLES.json").read_text())
    verify = json.loads((P855 / "VERIFY_V23.json").read_text())
    draft(tables, verify)
    idx = index(tables, verify)
    print(json.dumps({"deliverables": len(idx["deliverables"]), "arms": len(idx["arms"])}, indent=2))
