"""Repair the HG-Rec markdown math blocks against the PDF (no LaTeX source exists).

Each ``$$...$$`` block in the docling output is replaced by the equation
transcribed from the paper; the prose that docling swallowed into the math
blocks is re-inserted after the corresponding equation.
"""

from __future__ import annotations

import re
from pathlib import Path

MD = Path(__file__).resolve().parent / "md" / "04_HG-Rec.md"

BLOCKS = [
    # 0 eq(1)
    r"d_{\mathbb{B}}(x,y)=\frac{2}{\sqrt{c}}\,\operatorname{arctanh}\!\left(\sqrt{c}\,\bigl\|(-x)\oplus_c y\bigr\|\right)",
    # 1 eq(2) + prose
    r"x\oplus_c y=\frac{\left(1+2c\langle x,y\rangle+c\|y\|^{2}\right)x+\left(1-c\|x\|^{2}\right)y}{1+2c\langle x,y\rangle+c^{2}\|x\|^{2}\|y\|^{2}},\qquad \langle x,y\rangle:=x^{\top}y"
    "\n\n"
    "When $c\\to 0$, the Möbius addition (Chami et al., 2019; Liu et al., 2019) degrades into Euclidean addition. $d_{\\mathbb{B}}(x,y)$ grows exponentially near the boundary, naturally fitting the geometric characteristics of tree and hierarchical structures.",
    # 2 eq(3) + prose
    r"\exp_o^{c}(v)=\frac{1}{\sqrt{c}}\tanh\!\left(\sqrt{c}\|v\|\right)\frac{v}{\|v\|}"
    "\n\n"
    "where $\\tanh(x)=\\frac{e^{x}-e^{-x}}{e^{x}+e^{-x}}$ is the hyperbolic tangent function.",
    # 3 eq(4) + prose
    r"\log_o^{c}(h)=\frac{1}{\sqrt{c}}\,\operatorname{arctanh}\!\left(\sqrt{c}\|h\|\right)\frac{h}{\|h\|}"
    "\n\n"
    "where $\\operatorname{arctanh}(x)=\\frac{1}{2}\\ln\\frac{1+x}{1-x}$ is the inverse hyperbolic tangent function. In addition, for an arbitrary point $x\\in\\mathbb{B}_c^{n}$, $x\\neq o$, the maps can be obtained via parallel transport or by using Möbius subtraction.",
    # 4 eq(5)
    r"r_{\ell-1}^{\mathbb{H}}=\exp_o^{c}\!\left(r_{\ell-1}\right),\qquad e_{\ell,*}^{\mathbb{H}}=\exp_o^{c}\!\left(e_{\ell,*}\right)",
    # 5 eq(6)
    r"c_{\ell}=\arg\min_{i}\,d_{\mathbb{B}}\!\left(r_{\ell-1}^{\mathbb{H}},e_{\ell,i}^{\mathbb{H}}\right)",
    # 6 eq(7) + prose
    r"\begin{aligned} r_{\ell-1}&=\log_o^{c}\!\left(r_{\ell-1}^{\mathbb{H}}\right),\qquad e_{\ell,*}=\log_o^{c}\!\left(e_{\ell,*}^{\mathbb{H}}\right),\\ r_{\ell}&=r_{\ell-1}-e_{\ell,c_{\ell}}, \end{aligned}"
    "\n\n"
    "where $\\log_o^{c}(\\cdot)$ denotes the logarithmic map at the origin of the Poincaré ball. This design decouples similarity evaluation (performed in hyperbolic space) from residual computation (performed in the tangent space), enabling both hierarchical structure modeling and stable optimization.",
    # 7 eq(8) + prose
    r"\begin{aligned} s^{\mathbb{H}}&=\exp_o^{c}(s),\qquad \hat{s}^{\mathbb{H}}=\exp_o^{c}(\hat{s}),\\ \mathcal{L}_{recon}^{\mathbb{H}}&=d_{\mathbb{B}}\!\left(s^{\mathbb{H}},\hat{s}^{\mathbb{H}}\right)^{2},\\ \mathcal{L}_{rqvae}^{\mathbb{H}}&=\sum_{\ell=1}^{L}\Big[d_{\mathbb{B}}\!\left(\mathrm{sg}\left[r_{\ell-1}^{\mathbb{H}}\right],e_{\ell,c_{\ell}}^{\mathbb{H}}\right)^{2}+\beta\cdot d_{\mathbb{B}}\!\left(r_{\ell-1}^{\mathbb{H}},\mathrm{sg}\left[e_{\ell,c_{\ell}}^{\mathbb{H}}\right]\right)^{2}\Big],\\ \mathcal{L}^{\mathbb{H}}&=\mathcal{L}_{recon}^{\mathbb{H}}+\mathcal{L}_{rqvae}^{\mathbb{H}}, \end{aligned}"
    "\n\n"
    "where $\\mathrm{sg}[\\cdot]$ represents the stop-grad operation, and $\\beta$ is a loss coefficient.",
    # 8 eq(9)
    r"dV_{\mathbb{B}}(x)=\left(\frac{2}{1-c\|x\|^{2}}\right)^{n}dx",
    # 9 eq(10)
    r"\mathrm{Vol}_{\mathbb{B}}(\rho)=\omega_{n-1}\int_{0}^{\rho}\left(\sinh(\sqrt{c}\,t)\right)^{n-1}dt",
    # 10 eq(11)
    r"K_{\ell}\propto K_{1}\cdot e^{(n-1)\sqrt{c}\,\rho}",
    # 11 eq(12)
    r"K_{\ell}\propto K_{1}\cdot\gamma^{\ell}",
    # 12 eq(13)
    r"\mathcal{L}=-\sum_{u=1}^{|U|}\sum_{t=1}^{|C_u^{out}|}\log p\!\left(C_{u,t}^{out}\mid C_{u,<t}^{out},C_u^{in}\right)",
    # 13 eq(14)
    r"i_{\ell}^{*}(z):=\arg\min_{i\in\{1,\dots,K\}}\left\|r_{\ell-1}(z)-e_{\ell,i}\right\|",
    # 14 eq(15)
    r"V:=\bigcup_{\ell=0}^{L}\Sigma_{\ell},\quad\text{where}\quad \Sigma_{\ell}:=\mathcal{C}_1\times\mathcal{C}_2\times\cdots\times\mathcal{C}_{\ell}\ \text{and}\ \Sigma_0:=\{\text{root}\}",
    # 15 eq(16)
    r"E:=\left\{(s,s'):s\in\Sigma_{\ell},\ s'\in\Sigma_{\ell+1},\ s'=s\cdot e\right\}",
    # 16 eq(17)
    r"(i_1,i_2,\dots,i_{\ell})=(j_1,j_2,\dots,j_{\ell})",
    # 17 eq(18)
    r"i_k=j_k,",
    # 18 eq(19)
    r"s\in\Sigma_{\ell},\quad s'\in\Sigma_{\ell+1},\quad s'=s\cdot \mathbf{e}_{\ell+1,i_{\ell+1}}",
    # 19 eq(20)
    r"\|x\|=\left\|\tanh\!\left(\sqrt{c}\|v\|\right)\frac{v}{\sqrt{c}\|v\|}\right\|",
    # 20 eq(21)
    r"c\|x\|^{2}=c\cdot\frac{1}{c}\tanh^{2}\!\left(\sqrt{c}\|v\|\right)=\tanh^{2}\!\left(\sqrt{c}\|v\|\right)",
    # 21 eq(22)
    r"v=\log_o^{(c)}(x)=\frac{1}{\sqrt{c}}\operatorname{arctanh}\!\left(\sqrt{c}\|x\|\right)\frac{x}{\|x\|}",
    # 22 limit prose
    r"\text{When }\|x\|\to\frac{1}{\sqrt{c}},\ \operatorname{arctanh}\!\left(\sqrt{c}\|x\|\right)\to+\infty\ \text{and}\ \|v\|\to+\infty.",
    # 23 appendix B.3 lead-in + remaining limits (cleaned)
    r"\text{For }x\in\mathbb{B}_c^{n},\ c\|x\|^{2}<1\ \text{and}\ \sqrt{c}\|x\|<1.\ \text{Hence, }\sqrt{c}\|x\|\in[0,1).",
]


def main() -> int:
    text = MD.read_text(encoding="utf-8")
    parts = text.split("$$")
    assert (len(parts) - 1) % 2 == 0, "unbalanced math delimiters"
    out = [parts[0]]
    n = (len(parts) - 1) // 2
    assert n == len(BLOCKS), f"expected {len(BLOCKS)} blocks, found {n}"
    math_only = [b.split("\n\n")[0] for b in BLOCKS]
    for i in range(n):
        body = math_only[i]
        out.append("\n$$\n" + body + "\n$$\n")
        out.append(parts[2 * i + 2])
    new = "".join(out)
    # restore the two limits that docling had stored inside math blocks
    new = new.replace("$$\n\n$$", "")
    new = new.replace("M¨ obius", "Möbius").replace("Poincar´ e", "Poincaré")
    new = new.replace("Poincar´e", "Poincaré")
    new = re.sub(r"[ \t]+\n", "\n", new)
    new = re.sub(r"\n{3,}", "\n\n", new)
    MD.write_text(new, encoding="utf-8")
    print("replaced", n, "blocks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
