"""Check docling markdown quality for the ten papers.

Reports structural counts and whether the key LaTeX tokens of each paper's
central equations survived conversion (formula-enrichment sanity), so a silent
formula drop is visible instead of assumed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "md"

# Central-equation tokens that must appear if the formulas converted correctly.
EXPECT = {
    "01_LETTER": ["L_{", "quant", "\\mathcal{L}", "\\sum"],
    "02_CoST": ["\\mathcal{L}", "\\sum", "q", "z"],
    "03_QuaSID": ["\\mathcal{L}", "\\sum", "collision", "\\alpha"],
    "04_HG-Rec": ["\\tanh", "\\|", "\\sum", "c^"],
    "05_GuidedSID_CAT-ID2": ["\\mathcal{L}", "\\sum", "category", "ID"],
    "06_DRQ": ["L_{\\text{contrastive}}", "\\mathbb{E}", "\\lambda", "residual"],
    "07_R3-VAE": ["\\mathcal{L}", "\\sum", "r^", "\\alpha"],
    "08_GRIT-VQ": ["\\mathcal{L}", "\\sum", "r", "\\sigma"],
    "09_RotationTrick": ["R", "\\|", "q", "\\nabla"],
    "10_QINCo": ["\\sum", "W", "\\|", "softmax"],
    "11_HypRQ-VAE": ["\\sum", "\\mathcal{L}", "exp", "codebook"],
    "12_GeometryAwareHyperbolicRQVAE": ["\\sum", "\\mathcal{L}", "exp", "codebook"],
    "13_SDQ-VAE": ["\\sum", "\\mathcal{L}", "\\Phi", "codebook"],
    "14_SimVQ": ["\\mathcal{L}", "linear", "codebook"],
    "15_DIGER": ["\\sum", "\\mathcal{L}", "differentiable", "codebook"],
    "16_RQ-OPQ": ["\\sum", "\\mathcal{L}", "residual", "code"],
    "17_HyperVQ": ["\\exp", "\\oplus", "codebook"],
    "18_AdaSID": ["L_{\\mathrm{col}}", "\\mathcal{P}", "o_{ij}", "\\sum"],
    "19_MME-SID": ["\\mathcal{L}", "\\sum", "SID", "\\boldsymbol"],
    "20_HiD-VAE": ["\\mathcal{L}", "\\sum", "\\arg\\min", "\\boldsymbol"],
    "21_DiscRec": ["\\mathcal{L}", "\\sum", "\\arg\\min", "\\boldsymbol"],
    "22_ReSID": ["H", "\\mathbf", "\\sum", "Hungarian"],
    "23_CARE": ["\\mathcal{L}", "\\sum", "\\lambda", "contrastive"],
    "24_AST": ["\\mathrm{Sil}", "\\sum", "\\mathcal{I}", "MILP"],
    "25_PAT": ["\\mathcal{L}_{\\mathrm{pop}}", "\\hat{\\mathcal{L}}_{\\mathrm{pop}}", "E_{l,k}", "\\mathrm{pop}_{l,k}"],
    "26_CARD": ["\\mathcal{L}_{\\text{NUQ}}", "\\mathcal{T}^{-1}", "\\mathcal{L}_{\\text{overall}}", "\\boldsymbol{r}_{k-1}"],
    "27_SimCIT": ["\\boldsymbol{r}_{l+1}", "\\boldsymbol{e}_{c_l}^l", "\\hat{\\boldsymbol{z}}", "\\tau"],
    "28_GrIS": ["\\mathcal{L}_{\\mathrm{graph}}", "\\mathcal{L}_{\\mathrm{RQ}}", "\\operatorname{Tr}", "\\beta"],
    "29_PRQ-KMeans": ["\\mathbf{r}", "\\operatorname{norm}", "\\mathbf{c}", "\\top"],
    "30_FlexCode": ["\\mathcal{L}", "\\sum", "\\mathrm", "\\tau"],
    "31_LAMIA": ["\\mathbf", "\\texttt", "\\mathcal{L}", "\\sum"],
    "32_Tlow": ["\\log", "\\det", "\\mathbb", "\\mathbf"],
}

# AST is genuinely inline-heavy: the silhouette and capacity bounds are inline
# formulas, so fewer than five display blocks is not a conversion failure.
INLINE_HEAVY = {"24_AST"}


def main() -> int:
    rows = []
    for md in sorted(PAPERS.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        disp = len(re.findall(r"\$\$", text)) // 2
        inline = len(re.findall(r"(?<!\$)\$(?!\$)", text)) // 2
        headers = len(re.findall(r"^#{1,3} ", text, flags=re.M))
        tables = len(re.findall(r"^\|.*\|.*$", text, flags=re.M))
        want = EXPECT.get(md.stem, [])
        missing = [t for t in want if t not in text]
        rows.append({
            "paper": md.stem,
            "lines": text.count("\n"),
            "headers": headers,
            "table_rows": tables,
            "display_formulas": disp,
            "inline_formulas": inline,
            "missing_key_tokens": missing,
        })
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    bad = [r["paper"] for r in rows
           if (r["display_formulas"] < 5 and r["paper"] not in INLINE_HEAVY)
           or r["missing_key_tokens"]]
    print("SUSPECT:", bad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
