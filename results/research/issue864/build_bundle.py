"""Issue #864: assemble the compilable APPENDIX_BUNDLE_V23.tex (read-only)."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
P857 = REPO / "results/research/issue857"
P858 = REPO / "results/research/issue858"
P863 = REPO / "results/research/issue863"

tables = json.loads((P857 / "MAIN_TABLES.json").read_text())["arms"]
verify = json.loads((REPO / "results/research/issue855/VERIFY_V23.json").read_text())["motifs"]


def read(path):
    return path.read_text().rstrip("\n")


def main():
    formula = read(P858 / "LATEX_FORMULA_BLOCK.tex")
    main_table = read(P858 / "LATEX_MAIN_TABLE.tex")
    stage2 = read(P858 / "LATEX_STAGE2_DIAGNOSTICS.tex")
    refutations = read(P863 / "LATEX_COMPLETE_REFUTATIONS.tex")

    w = tables["graphwedge"]; m4 = tables["graphm4"]; m3 = tables["graphm3"]
    rc = tables["graphrecip"]; ffl = tables["graphffl"]
    vmin = min(v["procrustes_vs_frozen"] for v in verify.values())
    vmax = max(v["procrustes_vs_frozen"] for v in verify.values())

    doc = r"""\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs}
\usepackage[T1]{fontenc}
\title{K\_geo v23: a single curvature-driven kernel for five behavioural motifs\\
\large Paper appendix bundle (methods, results, diagnostics, complete refutations)}
\author{HiCurvRec}
\date{}
\begin{document}
\maketitle

\section{Method}\label{sec:method}

We place a single curvature-driven kernel on the motif adjacency $A$ of each of the five motifs; the
operator is shared across motifs and differs only through the frozen manifold calibration. With
$D=\operatorname{diag}(\mathrm{rowsum}(A))$, the normalised operator is
$S=D^{-1/2}AD^{-1/2}$ for the four undirected motifs and $S=D^{-1/2}A$ for the directed FFL motif;
the diffusion matrix is $G=S+\tfrac12 S^2$ with an explicit zero diagonal. Four block distances
$b_k$ (8-dimensional hyperbolic/spherical blocks) and their medians $\sigma_k$ define the score.

The kernel is built from the per-block ratio $r=(b/\sigma)^2$, the asymmetry
$\alpha=\rho e^{-(\rho-1)^2}$ with $\rho=\sum(-c)_+/\sum|c|$, the gate
$1-e^{-\max(\rho-1,0)^2}$ and the transition weight
$w=\operatorname{clip}((\operatorname{std}|c|/\operatorname{mean}|c|-0.265)/0.02,0,1)$; the amplitude
uses $\alpha$-weighted centring and the frozen asymmetric envelope. Three properties are enforced:
zero curvature returns $K\equiv1$ exactly; $K$ is positive and finite with explicit zero diagonals
and symmetric undirected weights; and there is no motif branch, no lookup table and no
$K_-\cdot K_+$ product.

The single shared implementation reproduces every arm's kernel weights bit-identically (max absolute
error """ + f"{verify['wedge']['weights_vs_tree_max_abs']:.1f}" + r""") and every frozen kernel
distribution exactly; the rebuilt coordinates match the frozen targets with Procrustes residuals in
[""" + f"{vmin:.2e}, {vmax:.2e}" + r"""] (Table~\ref{tab:verify}).

""" + formula + r"""

\section{Main results}\label{sec:results}

All five arms use the frozen four-card Stage2 recipe (1000 epochs, global batch 4096, seed 42) and the
frozen Stage3 protocol (150 epochs, beam 20, in-test trace). The final hits@10 are
""" + f"{w['stage3']['hits']}, {m4['stage3']['hits']}, {m3['stage3']['hits']}, {rc['stage3']['hits']}, {ffl['stage3']['hits']}" + r"""
for wedge, m4, m3, recip and ffl, i.e.
""" + f"{w['baseline']['delta_hits']:+.0f}, {m4['baseline']['delta_hits']:+.0f}, {m3['baseline']['delta_hits']:+.2f}, {rc['baseline']['delta_hits']:+.2f}, {ffl['baseline']['delta_hits']:+.2f}" + r"""
against the frozen Euclidean baselines (three-seed means for m3/recip/ffl). Table~\ref{tab:main}
reports the complete comparison including the paired win/loss on the same 24{,}772 rows.

""" + main_table + r"""

\section{Stage2 codebook diagnostics}\label{sec:stage2}

Table~\ref{tab:stage2} reports the Stage2 codebook diagnostics and the C3 admission status. All five
gates are \texttt{allow=true}; the warnings flag quantisation error or effective rank outside the
diagnostic band and never block admission.

""" + stage2 + r"""

\section{Pareto and alignment analysis}\label{sec:analysis}

The operator side was refined through the kernel-evolution boundary (\#830, \#834, \#839); the
midstream study \#849 then refuted all five remaining operator hypotheses, and the downstream study
\#853 refuted all six alignment hypotheses; the upstream calibration audit \#861 refuted its five
input-side hypotheses. The complete, machine-checked matrix is Table~\ref{tab:refutations-complete},
with the calibration fidelity in Table~\ref{tab:calibration}.

In particular, the graph gradient on the encoder is 12.7--69.7$\times$ the reconstruction gradient
(0.25--1.39$\times$ after the frozen weight and ramp) and conflicts with it (cosine $-0.36$ to
$-0.96$); the STE detaches every codebook (exactly zero graph gradient); the L1 prefix already carries
76--93\% of the cumulative target $R^2$; and the L1 first-loss is motif-invariant (12{,}292--13{,}600).
Consequently v23 is the legal Pareto frontier under the three hard constraints.

\section{Reproducibility}\label{sec:repro}

One shared implementation (\texttt{issue855/verify\_reference.py}) reproduces the five frozen targets;
all five Stage2/Stage3/Stage4 chains and R2 archives are cross-checked in
\texttt{issue855/LEDGER\_CROSSCHECK.json} (PASS), the paper tables are rendered and numerically
proofread in issue858, and the complete index is \texttt{issue859/FINAL\_AUDIT\_INDEX.json}.

\appendix
\section{Complete three-stage refutations}\label{app:refutations}

""" + refutations + r"""

\end{document}
"""
    (OUT / "APPENDIX_BUNDLE_V23.tex").write_text(doc, encoding="utf-8")
    print("wrote APPENDIX_BUNDLE_V23.tex", len(doc), "bytes")


if __name__ == "__main__":
    main()
