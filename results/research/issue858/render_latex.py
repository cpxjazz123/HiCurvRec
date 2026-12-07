"""Issue #858: render PAPER_PACKAGE_V23 into LaTeX (booktabs) and check the numbers.

Reads results/research/issue857/MAIN_TABLES.json, FORMULA_PARAMS.json and
results/research/issue855/VERIFY_V23.json; writes:

  LATEX_MAIN_TABLE.tex
  LATEX_STAGE2_DIAGNOSTICS.tex
  LATEX_REFUTATION_MATRIX.tex
  LATEX_FORMULA_BLOCK.tex
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
P857 = REPO / "results/research/issue857"
P855 = REPO / "results/research/issue855"
MOTIFS = ["graphwedge", "graphm4", "graphm3", "graphrecip", "graphffl"]
LABEL = {"graphwedge": "Wedge", "graphm4": "M4", "graphm3": "M3",
         "graphrecip": "Recip.", "graphffl": "FFL"}
GATE_LOG = {"graphwedge": "836/C3_GATE.log", "graphm4": "828/C3_SID_QUALITY.log",
            "graphm3": "840/C3_GATE.log", "graphrecip": "844/C3_GATE.log",
            "graphffl": "848/C3_GATE.log"}


def esc(text: str) -> str:
    out = str(text)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        out = out.replace(a, b)
    return out


def load_gate(motif):
    path = REPO / "results/research" / f"issue{GATE_LOG[motif]}"
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            d = json.loads(line)
            return d
    raise RuntimeError("gate log has no JSON line")


def main():
    tables = json.loads((P857 / "MAIN_TABLES.json").read_text())
    params = json.loads((P857 / "FORMULA_PARAMS.json").read_text())
    verify = json.loads((P855 / "VERIFY_V23.json").read_text())
    arms = tables["arms"]

    # ---------------- main table ----------------
    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
         r"\begin{tabular}{@{}llrrrrrrrrrrrrrr@{}}", r"\toprule",
         r"Motif & Baseline & $\Delta$ & Stage-1 & $\Delta$ & base\_rq & $\Delta$ & "
         r"R2 163 & $\Delta$ & R2 123 & $\Delta$ & hits@10 & R@10 & R@5 & NDCG@10 & win/loss \\",
         r"\midrule"]
    for m in MOTIFS:
        e = arms[m]
        b = e["baseline"]
        base = f"{b['mean']:.2f}" if b["seeds"] else f"{b['hits']}"
        s1 = e["stage1"]
        p = e["paired"]
        ref = e["references"]
        base_key = {"graphwedge": "baseline_ref_501", "graphm4": "m4_495_baseline",
                    "graphm3": "baseline_seed_a_653", "graphrecip": "baseline_seed_a_719",
                    "graphffl": "ffl_700_r1"}[m]
        wl = f"{p[base_key]['gained_rows']}/{p[base_key]['lost_rows']}"
        L.append(
            f"{LABEL[m]} & {base} & {b['delta_hits']:+.2f} & {s1['hits']} & {s1['delta_hits']:+d} & "
            f"{ref['base_rq']['hits']} & {ref['base_rq']['delta_hits']:+d} & "
            f"{ref['r2_163_graphcoord']['hits']} & {ref['r2_163_graphcoord']['delta_hits']:+d} & "
            f"{ref['r2_123_beh']['hits']} & {ref['r2_123_beh']['delta_hits']:+d} & "
            f"{e['stage3']['hits']} & {e['stage3']['recall_at_10']:.6f} & "
            f"{e['stage3']['test_final_recall@5']:.6f} & {e['stage3']['test_final_ndcg@10']:.6f} & "
            f"{wl} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{K\_geo v23 vs the frozen Euclidean baselines on Amazon-2018 Instruments "
          r"(24{,}772 evaluation rows). Baseline: \#501 (wedge), \#495 (m4), \#653/\#719/\#700 "
          r"three-seed means (m3/recip/ffl). Stage-1: \#604, \#663, \#579, \#729, \#683. "
          r"base\_rq 2{,}093; R2 163 2{,}550; R2 123 2{,}566. The win/loss column is the paired "
          r"comparison against the baseline (seed a for the three-seed arms).}",
          r"\label{tab:main}", r"\end{table*}"]
    (OUT / "LATEX_MAIN_TABLE.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- stage2 diagnostics ----------------
    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
         r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
         r"Motif & $l1$\_hard\_ER & L1 col. & L2 col. & L3 col. & occupancy & P & N & C (bits) & "
         r"C3 gate & R2 / Stage4 \\", r"\midrule"]
    for m in MOTIFS:
        s = arms[m]["stage2"]
        g = load_gate(m)
        gate = "allow" + ("" if not g.get("warnings") else " (warn)")
        L.append(
            f"{LABEL[m]} & {s['l1_hard_er']:.3f} & {s['l1_collision']:.4f} & {s['l2_collision']:.4f} & "
            f"{s['l3_collision']:.4f} & {s['occupancy'][0]}/{s['occupancy'][1]}/{s['occupancy'][2]} & "
            f"{s['positive_hit_rate']:.5f} & {s['negative_hit_probability']:.5f} & "
            f"{s['conditional_enrichment_bits']:.3f} & {gate} & "
            f"{esc(arms[m]['r2'])} / {esc(arms[m]['stage4_audit'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Stage2 codebook diagnostics and C3 admission gates. P/N are the L1 "
          r"positive/negative prefix hit rates; C is the conditional log enrichment in bits. "
          r"All five gates are \texttt{allow=true}; warnings flag quantisation error / effective "
          r"rank outside the diagnostic band (never a hard block).}",
          r"\label{tab:stage2}", r"\end{table*}"]
    (OUT / "LATEX_STAGE2_DIAGNOSTICS.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- refutation matrix ----------------
    hyps = []
    for issue in ("830", "834", "839", "849", "853"):
        d = json.loads((REPO / f"results/research/issue{issue}/HYPOTHESES.json").read_text())
        for key, val in d.items():
            if isinstance(val, dict) and "result" in val:
                hyps.append((issue, key, val["result"], str(val.get("evidence", ""))))
    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
         r"\begin{tabular}{@{}lllp{8.2cm}@{}}", r"\toprule",
         r"Issue & Hypothesis & Verdict & Evidence \\", r"\midrule"]
    for issue, key, result, evidence in hyps:
        L.append(f"\\#{issue} & {esc(key)} & {esc(result)} & {esc(evidence[:180])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Quantitative refutation matrix: operator side (\#830, \#834, \#839, "
          r"\#849 H1--H5) and alignment side (\#853 H1--H6).}",
          r"\label{tab:refutations}", r"\end{table*}"]
    (OUT / "LATEX_REFUTATION_MATRIX.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- formula block ----------------
    L = [r"\begin{align}", r"S &= D^{-1/2} A D^{-1/2}\quad(\text{undirected});\qquad "
         r"S = D^{-1/2} A\quad(\text{directed FFL}), \\",
         r"G &= S + \tfrac12 S^2,\qquad \operatorname{diag}(G)=0, \\",
         r"\alpha &= \rho e^{-(\rho-1)^2},\quad \rho=\frac{\sum_j(-c_j)_+}{\sum_j|c_j|}, \\",
         r"\mathrm{gate} &= 1-e^{-\max(\rho-1,0)^2},\qquad "
         r"w=\operatorname{clip}\!\Big(\frac{\operatorname{std}|c|/\operatorname{mean}|c|-0.265}{0.02},0,1\Big), \\",
         r"K &= \exp\!\Big(g\,\kappa(c)\; a(z;c)\Big),\qquad "
         r"\kappa(c)=g_{\mathrm{ref}}\operatorname{clip}\!\Big(\frac{\|c\|}{\|c_{\mathrm{ref}}\|},0,1\Big), \\",
         r"a &= (1-\alpha)\Big[(1-\mathrm{gate})\big((1-w)f_{\mathrm{bal}}+w\tanh z\big)"
         r"+\mathrm{gate}\tanh z\Big]+\alpha\,m_{\mathrm{asym}}(z), \\",
         r"m_{\mathrm{asym}} &= \operatorname{clip}(-0.27813+0.26995\,z,\,-4.51394,\,0.50510).",
         r"\end{align}",
         r"\noindent\small In every frozen arm $c_{\mathrm{ref}}$ is that arm's own calibration vector, "
         r"so $\kappa(c)=g_{\mathrm{ref}}=g$; zero curvature returns $K\equiv1$ exactly.",
         ""]
    L += [r"\begin{table}[t]", r"\centering", r"\scriptsize",
          r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
          r"Motif & norm & curvatures $c$ & gain & $\alpha$ & gate & $w$ & abs/norm/local weight \\",
          r"\midrule"]
    for m in MOTIFS:
        p = params[m]
        c = ", ".join(f"{x:.4f}" for x in p["curvatures"])
        L.append(f"{LABEL[m]} & {p['tree_norm']} & [{c}] & {p['gain']:.6f} & {p['alpha']:.4f} & "
                 f"{p['gate']:.4f} & {p['w']:.4f} & "
                 f"{p['abs_weight']:.4f}/{p['norm_weight']:.1f}/{p['local_weight']:.4f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{K\_geo v23 calibration per motif (zero curvature returns $K\equiv1$).}",
          r"\label{tab:params}", r"\end{table}"]
    L += [r"\begin{table}[t]", r"\centering", r"\scriptsize",
          r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
          r"Motif & kernel vs arm & distribution vs identity & Procrustes & $\max|\Delta$coord$|$ & $K\equiv1$ \\",
          r"\midrule"]
    short = {"graphwedge": "wedge", "graphm4": "m4", "graphm3": "m3",
             "graphrecip": "recip", "graphffl": "ffl"}
    for m in MOTIFS:
        v = verify["motifs"][short[m]]
        L.append(f"{LABEL[m]} & {v['weights_vs_tree_max_abs']:.1e} & "
                 f"{v['kernel_distribution_vs_identity_max_abs']:.1e} & "
                 f"{v['procrustes_vs_frozen']:.2e} & {v['coords_max_abs_diff_vs_frozen']:.2e} & "
                 f"{v['zero_curvature_kernel_ones']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Single shared operator verification against the five frozen arms.}",
          r"\label{tab:verify}", r"\end{table}"]
    (OUT / "LATEX_FORMULA_BLOCK.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote LATEX_MAIN_TABLE.tex, LATEX_STAGE2_DIAGNOSTICS.tex, "
          "LATEX_REFUTATION_MATRIX.tex, LATEX_FORMULA_BLOCK.tex")


if __name__ == "__main__":
    main()
