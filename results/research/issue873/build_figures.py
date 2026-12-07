"""Issue #873: render the four paper figures from issue872 PLOT_DATA_V23.json (read-only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PLOT = REPO / "results/research/issue872/PLOT_DATA_V23.json"

C_V23 = "#0072B2"
C_BASE = "#8C8C8C"
C_STAGE1 = "#E69F00"
C_BASE_RQ = "#D55E00"
C_SEQ = ["#0072B2", "#56B4E9", "#009E73", "#F0E442"]
C_HIT = "#D9D9D9"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
})


def fmt(x: float) -> str:
    if isinstance(x, int) or float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:,.2f}"


def rate(x: float) -> str:
    return f"{x:.4f}"


def secs(x: float) -> str:
    return f"{x:.3f}"


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    data = json.loads(PLOT.read_text())
    A, B, C, D = data["series"]["A"], data["series"]["B"], data["series"]["C"], data["series"]["D"]
    motifs = [x["motif"] for x in A]
    groups = ["K_geo v23", "frozen Euclidean baseline", "Stage-1", "base_rq"]
    colors = [C_V23, C_BASE, C_STAGE1, C_BASE_RQ]
    hits = {g: [] for g in groups}
    for item in A:
        by = {g["group"]: g for g in item["groups"]}
        for g in groups:
            hits[g].append(by[g]["hits"])
    delta = [x["delta_hits_vs_baseline"] for x in C]

    # fig1: grouped hits@10 with net gain annotations
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    x = np.arange(len(motifs))
    w = 0.2
    for i, (g, col) in enumerate(zip(groups, colors)):
        ax.bar(x + (i - 1.5) * w, hits[g], w, label=g, color=col,
               edgecolor="white", linewidth=0.4)
    for xi, d, v in zip(x, delta, hits["K_geo v23"]):
        ax.text(xi - 1.5 * w, v + 40, f"+{fmt(d)}", ha="center", va="bottom",
                fontsize=6.8, color=C_V23, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(motifs)
    ax.set_ylabel("hits@10")
    ax.set_ylim(0, 3050)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    save(fig, "fig1_motif_gains")

    # fig2: conditional rates + first-loss composition
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    cond = [x["conditional_L2_given_L1"] for x in B]
    cond3 = [x["conditional_L3_given_L2"] for x in B]
    ax1.bar(x - 0.19, cond, 0.36, label="L2|L1", color=C_V23, edgecolor="white", linewidth=0.4)
    ax1.bar(x + 0.19, cond3, 0.36, label="L3|L2", color="#56B4E9", edgecolor="white", linewidth=0.4)
    ax1.set_xticks(x); ax1.set_xticklabels(motifs)
    ax1.set_ylabel("conditional hit rate")
    ax1.set_ylim(0, 1.0)
    ax1.legend(frameon=False, ncol=2, loc="upper left")
    ax1.set_title("(a) conditional hits", loc="left", fontsize=8.5)

    comp = ["L1", "L2", "L3", "full_SID"]
    labels = {"L1": "first L1", "L2": "first L2", "L3": "first L3", "full_SID": "full SID"}
    bottom = np.zeros(len(motifs))
    for comp_name, col in zip(comp, C_SEQ):
        vals = np.array([x["first_loss"][comp_name] for x in B], dtype=float)
        ax2.bar(x, vals, 0.62, bottom=bottom, label=labels[comp_name], color=col,
                edgecolor="white", linewidth=0.4)
        bottom += vals
    hit_vals = np.array(hits["K_geo v23"], dtype=float)
    ax2.bar(x, hit_vals, 0.62, bottom=bottom, label="hit@10", color=C_HIT,
            edgecolor="white", linewidth=0.4)
    ax2.set_xticks(x); ax2.set_xticklabels(motifs)
    ax2.set_ylabel("rows")
    ax2.set_title("(b) first-loss composition", loc="left", fontsize=8.5)
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h2, l2, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    save(fig, "fig2_level_breakdown")

    # fig3: total offline time vs hits gain
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    xs = [x["total_s"] for x in C]
    ys = [x["delta_hits_vs_baseline"] for x in C]
    ax.scatter(xs, ys, s=42, color=C_V23, zorder=3, edgecolor="white", linewidth=0.6)
    for xi, yi, m, kn, sv in zip(xs, ys, motifs, [x["kernel_s"] for x in C], [x["svd_s"] for x in C]):
        ax.annotate(f"{m} (k {kn:.3f}/{sv:.3f} s)", (xi, yi), textcoords="offset points",
                    xytext=(5, 4), fontsize=6.5)
    ax.axhline(0, color="#BBBBBB", linewidth=0.6, linestyle="--")
    ax.set_xlabel("total offline construction (s)")
    ax.set_ylabel("Δhits@10 vs frozen baseline")
    ax.text(0.02, 0.97, "0 extra parameters at inference", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.8, color="#444444",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
    save(fig, "fig3_overhead_vs_gain")

    # fig4: external ranking with v23/base_rq reference lines
    ext = D["external_arms"][::-1]  # ascending for horizontal bars (largest on top)
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    y = np.arange(len(ext))
    ax.barh(y, [e["hits"] for e in ext], color="#7FA8C9", height=0.72,
            edgecolor="white", linewidth=0.3)
    ax.set_yticks(y); ax.set_yticklabels([e["method"] for e in ext], fontsize=6.8)
    ax.set_xlabel("hits@10")
    ax.set_xlim(0, 2650)
    ax.axvline(D["base_rq"], color=C_BASE_RQ, linestyle=":", linewidth=1.0,
               label=f"base_rq {fmt(D['base_rq'])}")
    ax.axvline(D["v23_mean"], color=C_V23, linestyle="--", linewidth=1.1,
               label=f"K_geo v23 mean {D['v23_mean']:.2f}")
    ax.axvline(D["v23_best"], color="#009E73", linestyle="-", linewidth=1.1,
               label=f"K_geo v23 best {fmt(D['v23_best'])}")
    for e, yi in zip(ext, y):
        ax.text(e["hits"] - 15, yi, fmt(e["hits"]), va="center", ha="right",
                fontsize=6.2, color="white")
    h4, l4 = ax.get_legend_handles_labels()
    fig.legend(h4, l4, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.05), frameon=False)
    save(fig, "fig4_external_ranking")

    fdata = {
        "schema": "genrec.issue873.figure_data/1",
        "source": {"path": str(PLOT.relative_to(REPO)), "sha256": hashlib.sha256(PLOT.read_bytes()).hexdigest()},
        "n_motifs": len(motifs), "n_external": len(D["external_arms"]),
        "fig1": {"motifs": motifs, "groups": groups, "hits": hits, "delta": delta},
        "fig2": {"motifs": motifs, "conditional_L2_given_L1": cond, "conditional_L3_given_L2": cond3,
                 "first_loss": [x["first_loss"] for x in B], "hits": hits["K_geo v23"]},
        "fig3": {"motifs": motifs, "total_s": xs, "delta": ys,
                 "kernel_s": [x["kernel_s"] for x in C], "svd_s": [x["svd_s"] for x in C]},
        "fig4": {"external": D["external_arms"], "base_rq": D["base_rq"],
                 "v23_mean": D["v23_mean"], "v23_best": D["v23_best"],
                 "external_mean": sum(e["hits"] for e in D["external_arms"]) / len(D["external_arms"])},
    }
    (OUT / "FIGURE_DATA.json").write_text(json.dumps(fdata, indent=2) + "\n", encoding="utf-8")

    d1 = [f"+{fmt(v)}" for v in delta]
    cap = r"""% LaTeX figure templates for the four rendered figures (issue872 PLOT_DATA_V23).
% Compile from results/research/issue873/ so the relative \includegraphics paths resolve.
\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{fig1_motif_gains.pdf}
\caption{Per-motif hits@10 for K\_geo v23 against the frozen Euclidean baseline, the Stage-1
reference and base\_rq. K\_geo v23 reaches """ + " / ".join(fmt(v) for v in hits["K_geo v23"]) + r"""
on wedge / m4 / m3 / recip / ffl; the frozen Euclidean baseline is """ + " / ".join(fmt(v) for v in hits["frozen Euclidean baseline"]) + r""",
Stage-1 is """ + " / ".join(fmt(v) for v in hits["Stage-1"]) + r""", and base\_rq is """ + fmt(hits["base_rq"][0]) + r""".
The net gains over the frozen baseline are """ + " / ".join(d1) + r""".}
\label{fig:motif-gains}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{fig2_level_breakdown.pdf}
\caption{Conditional hits and first-loss composition. (a) L2$|$L1 ranges
""" + rate(min(cond)) + " to " + rate(max(cond)) + r""" and L3$|$L2 ranges """ + rate(min(cond3)) + " to " + rate(max(cond3)) + r""".
(b) stacked first-loss rows (L1 / L2 / L3 / full SID) plus the rows that hit@10, per motif.}
\label{fig:level-breakdown}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.62\linewidth]{fig3_overhead_vs_gain.pdf}
\caption{Offline construction cost versus hits@10 gain. Total kernel+SVD time ranges
""" + secs(min(xs)) + " to " + secs(max(xs)) + r""" s (kernel """ + secs(min(fdata["fig3"]["kernel_s"])) + " to " + secs(max(fdata["fig3"]["kernel_s"])) + r""" s,
SVD """ + secs(min(fdata["fig3"]["svd_s"])) + " to " + secs(max(fdata["fig3"]["svd_s"])) + r""" s) and the gain over the frozen
Euclidean baseline is """ + fmt(min(ys)) + " to " + fmt(max(ys)) + r""". The kernel adds 0 parameters at inference.}
\label{fig:overhead-gain}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.72\linewidth]{fig4_external_ranking.pdf}
\caption{External tokenizer ranking under the frozen protocol. The """ + str(len(D["external_arms"])) + r""" completed external
reproductions range """ + fmt(min(e["hits"] for e in D["external_arms"])) + " to " + fmt(max(e["hits"] for e in D["external_arms"])) + r""" (mean """ + f"{sum(e['hits'] for e in D['external_arms'])/len(D['external_arms']):,.2f}" + r""").
K\_geo v23 has mean """ + f"{D['v23_mean']:.2f}" + r""" and best """ + fmt(D["v23_best"]) + r"""; base\_rq is """ + fmt(D["base_rq"]) + r""".}
\label{fig:external-ranking}
\end{figure*}
"""
    (OUT / "FIGURES_CAPTIONS.tex").write_text(cap, encoding="utf-8")
    print(json.dumps({"figures": 4, "files": 8, "n_motifs": len(motifs),
                      "n_external": len(D["external_arms"])}, indent=2))


if __name__ == "__main__":
    main()
