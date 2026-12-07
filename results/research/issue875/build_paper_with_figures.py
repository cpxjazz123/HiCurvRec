"""Issue #875: merge the four issue873 vector figures into the issue870 paper (read-only)."""
from __future__ import annotations

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = REPO / "results/research/issue870/PAPER_EXPERIMENTS_COMPLETE.tex"
CAPS = REPO / "results/research/issue873/FIGURES_CAPTIONS.tex"
FIGS = ["fig1_motif_gains.pdf", "fig2_level_breakdown.pdf",
        "fig3_overhead_vs_gain.pdf", "fig4_external_ranking.pdf"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def figure_blocks() -> list[str]:
    blocks = []
    for part in CAPS.read_text().split("\\begin{figure*}")[1:]:
        body = part.rstrip()
        assert body.endswith("\\end{figure*}")
        blocks.append("\\begin{figure*}" + body + "\n")
    assert len(blocks) == 4
    return blocks


def insert_before(text: str, anchor: str, payload: str) -> str:
    assert anchor in text, anchor
    return text.replace(anchor, payload + anchor, 1)


def main() -> None:
    text = BASE.read_text()
    fig1, fig2, fig3, fig4 = figure_blocks()
    for name in FIGS:
        assert name in "".join([fig1, fig2, fig3, fig4]), name

    anchor = "\\usepackage[T1]{fontenc}"
    assert anchor in text
    text = text.replace(anchor, anchor + "\n\\usepackage{graphicx}\n"
                        "\\graphicspath{{../issue873/}{results/research/issue873/}}", 1)

    text = insert_before(
        text, "\\section{Stage2 codebook diagnostics}",
        "The per-motif hits@10 of Figure~\\ref{fig:motif-gains} are decomposed in "
        "Figure~\\ref{fig:level-breakdown}, which separates the conditional hits from the first-loss rows.\n\n"
        + fig1 + "\n" + fig2 + "\n")

    text = insert_before(
        text, "\\section{External tokenizer baselines}",
        "Figure~\\ref{fig:overhead-gain} relates the offline construction cost to the hits@10 gain; the "
        "kernel adds no inference parameters.\n\n" + fig3 + "\n")

    text = insert_before(
        text, "\\appendix",
        "Figure~\\ref{fig:external-ranking} ranks the 21 completed external reproductions against "
        "base\\_rq and the K\\_geo v23 mean and best.\n\n" + fig4 + "\n")

    (OUT / "PAPER_EXPERIMENTS_WITH_FIGURES.tex").write_text(text, encoding="utf-8")
    print(f"base       {BASE.relative_to(REPO)} sha256={sha256(BASE)}")
    print(f"captions   {CAPS.relative_to(REPO)} sha256={sha256(CAPS)}")
    for name in FIGS:
        print(f"figure     results/research/issue873/{name} sha256={sha256(REPO / 'results/research/issue873' / name)}")
    print(f"wrote PAPER_EXPERIMENTS_WITH_FIGURES.tex {len(text)} bytes "
          f"sha256={sha256(OUT / 'PAPER_EXPERIMENTS_WITH_FIGURES.tex')}")


if __name__ == "__main__":
    main()
