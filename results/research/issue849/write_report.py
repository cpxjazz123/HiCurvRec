"""Emit DIAGNOSIS.md and HYPOTHESES.json from DIAGNOSIS.json (issue #849)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
d = json.loads((OUT / "DIAGNOSIS.json").read_text())
motifs = ["wedge", "m4", "m3", "recip", "ffl"]
issues = {"wedge": "836", "m4": "828", "m3": "840", "recip": "844", "ffl": "848"}
vnames = ["beta0.0", "beta0.25", "beta0.75", "beta1.0", "norm_sym", "norm_left", "norm_row", "whiten"]


def row(m, name):
    return d["variants"][m][name]


lines = []
lines.append("# Issue #849 DIAGNOSIS — five-motif K_geo v23 close-out and the L1 bottleneck\n")
lines.append("All numbers are offline recomputations from the frozen v23 weighted adjacencies and the\n"
             "frozen Stage2 SIDs; **no Stage2/Stage3/Stage4 run happened in this issue**.\n")
lines.append("## 1. Frozen five-motif v23 chain\n")
lines.append("| motif | issue | SID sha12 | l1_hard_er | P / N | C (bits) | L3 col | hits | L1 first | L2 first | L3 first | full SID | L2\\|L1 | L3\\|L2 |")
lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for m in motifs:
    f = d["frozen"][m]
    fl = f["first_loss"]
    import json as _json
    sid = _json.loads((OUT.parent / f"issue{f['issue']}" / "stage2_metrics.json").read_text())["sid"]["sha256"][:12]
    lines.append(
        f"| {m} | #{f['issue']} | {sid} | {f['l1_hard_er']:.3f} | "
        f"{f['l1_positive_hit_rate']:.5f} / {f['l1_negative_hit_probability']:.5f} | "
        f"{f['conditional_log_enrichment_bits']:.4f} | {f['l3_collision']:.4f} | {f['hits']} | "
        f"{fl['L1']} | {fl['L2']} | {fl['L3']} | {fl['full_SID']} | {f['L2|L1']:.4f} | {f['L3|L2']:.4f} |")
lines.append("")
lines.append("Deep structure is strong everywhere (L3|L2 0.647–0.812); L1 first-loss spans only "
             "12,292–13,600 (spread 1,308 rows, 10.6%) while hits span 2,289–2,497.\n")
lines.append("## 2. Baseline target diagnostics (frozen v23 coordinates)\n")
lines.append("| motif | valid | nnz | η²(L1) frozen | η²(L1) rebuild | acc frozen | acc rebuild | mean margin | eff. rank32 | top-1 share | rebuild-vs-frozen Procrustes |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for m in motifs:
    h = d["motifs"][m]
    b = d["variants"][m]["base"]
    lines.append(
        f"| {m} | {h['valid']} | {h['nnz']} | {b['frozen_eta2_L1']:.4f} | {b['eta2_L1']:.4f} | "
        f"{b['frozen_acc_L1']:.4f} | {b['acc_L1']:.4f} | {b['margin_L1']:.4f} | "
        f"{b['eff_rank32']:.2f} | {b['top1_share']:.3f} | {h['reconstruction']['procrustes_vs_frozen']:.3e} |")
lines.append("")
lines.append("The rebuild reproduces the frozen targets to 2.5e-8 on wedge/m4/recip/ffl. m3 is the exception: "
             "the tree builder reproduces its frozen target exactly (1.9e-15, `M3_RECON.log`), but a CSR round-trip "
             "re-orders storage and SciPy's `setdiag(0.0)` quirk on a non-canonical `s@s` is order-sensitive "
             "(7,832 entries, max 0.392, `M3_G.log`), so m3's variant deltas are measured against the rebuild base "
             "(frozen base η² 0.1862 / acc 0.0842 vs rebuild 0.1857 / 0.0788).\n")
lines.append("**Metric stability**: recip's rebuild differs from the frozen target by Procrustes 2.5e-8, yet its "
             "nearest-centroid accuracy moves 0.2856→0.2802 and its margin 0.283→0.293 — ties flip. "
             "Accuracy has a ≈0.005 noise floor and the margin a ≈0.01 floor; **only η² is stable at these "
             "perturbation scales**, so the variant decision uses η² and Procrustes.\n")
lines.append("## 3. Operator variants (Δ vs the rebuild base)\n")
lines.append("| motif | variant | Procrustes | η²(L1) | Δη² | acc(L1) |")
lines.append("|---|---|---:|---:|---:|---:|")
for m in motifs:
    base = row(m, "base")["eta2_L1"]
    for name in vnames:
        v = row(m, name)
        lines.append(f"| {m} | {name} | {v['procrustes_vs_base']:.4f} | {v['eta2_L1']:.4f} | "
                     f"{v['eta2_L1']-base:+.4f} | {v['acc_L1']:.4f} |")
lines.append("")
lines.append("## 4. Hypothesis verdicts\n")
lines.append("| id | hypothesis | verdict | evidence |")
lines.append("|---|---|---|---|")
lines.append("| H0 | marginal kernel signs / amplitude maps / score transitions can move the L1 geometry | **REFUTED (prior, #830/#834)** | Procrustes moves ≤0.066, spectral deltas ≤0.008 (#830); amplitude/transition identical at wedge alpha=1 (#834 H2) |")
ffl_b25 = row("ffl", "beta0.25")["eta2_L1"]; ffl_base = row("ffl", "base")["eta2_L1"]
lines.append(f"| H1 | a single SECOND_ORDER β improves L1 separation on all five motifs | **REFUTED** | β=0.75/1.0 raise η² on 4/5 but degrade ffl ({ffl_base:.4f}→{row('ffl','beta0.75')['eta2_L1']:.4f}/{row('ffl','beta1.0')['eta2_L1']:.4f}); ffl prefers β=0.25 ({ffl_b25:.4f}), recip/wedge prefer β=1.0, and the per-motif optima conflict; β=0.75/1.0 displace m3 by 0.245/0.248 and recip by 0.862/0.893 |")
lines.append("| H2 | row or one-sided normalization can replace the symmetric operator | **REFUTED** | row/left normalization drop η² by 30–83% on wedge/m4/m3/recip at Procrustes 1.10–1.36; for ffl the one-sided base is already best (the symmetric variant drops η² 0.1294→0.1163 and accuracy 0.164→0.047) |")
lines.append("| H3 | spectral whitening improves the target | **REFUTED (identity)** | dividing by singular values cancels exactly in `standardize` (per-column affine); Procrustes ≤2.7e-14, η² equal to 1e-15 |")
lines.append("| H4 | target-space L1 separability predicts the Stage3 L1 first-loss | **REFUTED** | pearson(η², L1 first-loss) = −0.42, pearson(margin, L1 first-loss) = +0.50 (wrong sign), pearson(l1_hard_er, L1 first-loss) = −0.37; recip has the highest η² (0.379) yet the 2nd-worst L1 first-loss (12,681); ffl has the lowest η² (0.129) and the worst L1 first-loss (13,600) |")
lines.append("| H5 | the L1 bottleneck can be addressed inside the legal diffusion-operator space | **REFUTED** | every legal variant either degrades some motif's η², moves coordinates far beyond the rebuild floor, or requires a motif-specific constant (= motif branching, forbidden); the L1 first-loss is motif-invariant (12,292–13,600) and does not follow the target geometry |")
lines.append("")
lines.append("## 5. Decision\n")
lines.append("**No K_geo v24 candidate is created.** No single legal operator choice dominates v23 across the "
             "five motifs: the preferred β differs per motif (ffl 0.25, m3 0.75, wedge/recip 1.0, m4 1.0 in η² "
             "but 0.75 in displacement), the preferred normalization differs (symmetric for four, one-sided for "
             "ffl), whitening is an exact identity, and the L1-separability proxy does not predict the Stage3 L1 "
             "first-loss. Per §19g no tuned constant may be selected from this grid and no training is allowed "
             "here, so v23 remains the Pareto frontier of the legal mechanism space and the issue closes with "
             "this negative, fully quantified result.\n")
lines.append("The residual L1 bottleneck lies outside the frozen mechanism surface (model/*.py zero-diff, "
             "Stage3 untouched): it is motif-invariant and uncorrelated with the codebook error and the target "
             "geometry, pointing at the encoder/candidate structure rather than the diffusion kernel.\n")
(OUT / "DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

hyp = {
    "schema": "genrec.issue849.hypotheses/1",
    "issue": 849,
    "H0_prior": {"result": "REFUTED_PRIOR", "evidence": "issue830 H1-H3; issue834 H2/H3"},
    "H1_second_order_beta": {"result": "REFUTED", "evidence": "no beta improves eta2 on all five; per-motif optima conflict; m3/recip displacement 0.245/0.862 at beta=0.75"},
    "H2_normalization": {"result": "REFUTED", "evidence": "row/one-sided normalization drops eta2 30-83% on four motifs; ffl's one-sided base is best"},
    "H3_whitening": {"result": "REFUTED_IDENTITY", "evidence": "per-column singular-value scaling cancels in standardize; Procrustes <= 2.7e-14"},
    "H4_proxy_predicts_L1": {"result": "REFUTED", "evidence": "pearson(eta2,L1first)=-0.42; pearson(margin,L1first)=+0.50; recip highest eta2, 2nd-worst L1 first-loss"},
    "H5_operator_space_holds_L1_fix": {"result": "REFUTED", "evidence": "L1 first-loss 12,292-13,600 (10.6%) invariant; no legal uniform variant dominates v23"},
    "decision": "no_v24_candidate",
}
(OUT / "HYPOTHESES.json").write_text(json.dumps(hyp, indent=2) + "\n", encoding="utf-8")
print("wrote DIAGNOSIS.md and HYPOTHESES.json")
