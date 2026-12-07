"""Issue #867: assemble APPENDIX_BUNDLE_V23_FINAL.tex (issue864 bundle + issue865 overhead tables)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = REPO / "results/research/issue864/APPENDIX_BUNDLE_V23.tex"
OVERHEAD = REPO / "results/research/issue865/LATEX_OVERHEAD_TABLE.tex"

base = BASE.read_text()
overhead = OVERHEAD.read_text().rstrip("\n")

section = r"""\section{Complexity and zero inference overhead}\label{sec:overhead}

The curvature kernel runs once, offline, when the diffusion target is built; it participates neither in
the RQ-VAE codebook assignment nor in the Stage3 T5 forward. Table~\ref{tab:overhead} reports the
measured single-CPU construction cost for the five motifs (kernel block distances and weights, the
target SVD, and the zero-curvature path), and Table~\ref{tab:params-overhead} the parameter accounting:
the RQ-VAE is identical on every arm and to the frozen source baseline, the auxiliary readout used
during Stage2 training is discarded at inference, and the Stage3 T5 non-embedding parameters are
identical across arms. The kernel therefore adds zero parameters and zero inference FLOPs; the only
arm-dependent quantity is the data-determined SID token range that sizes the T5 embedding.

""" + overhead + r"""

"""
marker = "\\appendix"
assert marker in base
final = base.replace(marker, section + marker, 1)
(OUT / "APPENDIX_BUNDLE_V23_FINAL.tex").write_text(final, encoding="utf-8")
print("wrote APPENDIX_BUNDLE_V23_FINAL.tex", len(final), "bytes")
