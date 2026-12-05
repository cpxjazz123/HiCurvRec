"""arXiv LaTeX source -> Markdown with exact math (pandoc + math normalisation).

The PDFs' docling formulas are lossy; the LaTeX sources give exact equations.
Pandoc's markdown writer emits display math wrapped in ``$$\\begin{equation}``
which MathJax/KaTeX cannot render, so wrappers are stripped, alignment
environments become ``aligned``, and text-only LaTeX commands are rewritten to
MathJax-safe forms.
"""

from __future__ import annotations

import gzip
import re
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OUT = ROOT / "papers_tex"
PANDOC = next((ROOT / "bin").glob("pandoc-*/bin/pandoc"))

MATH_ENVS = ("equation", "equation*", "displaymath")
ALIGN_ENVS = ("align", "align*", "gather", "gather*", "multline", "multline*",
              "eqnarray", "eqnarray*", "split")


def extract(arch: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(arch) as tar:
            tar.extractall(dest, filter="data")
    except tarfile.ReadError:
        raw = gzip.decompress(arch.read_bytes())
        (dest / "main.tex").write_bytes(raw)


def find_main(root: Path) -> Path | None:
    cands = list(root.rglob("*.tex"))
    docs = [p for p in cands if "\\documentclass" in p.read_text(errors="ignore")]
    pool = docs or cands
    return max(pool, key=lambda p: p.stat().st_size) if pool else None


def expand(path: Path, seen: set[Path] | None = None, depth: int = 0) -> str:
    seen = seen or set()
    path = path.resolve()
    if path in seen or depth > 8:
        return ""
    seen.add(path)
    text = path.read_text(errors="ignore")

    def repl(m: re.Match[str]) -> str:
        name = m.group(1).strip()
        for cand in (path.parent / name, path.parent / (name + ".tex"),
                     path.parent / "sections" / (name + ".tex")):
            if cand.is_file():
                return expand(cand, seen, depth + 1)
        return ""

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", repl, text)


def _clean_block(m: re.Match[str]) -> str:
    body = m.group(1)
    body = re.sub(r"\n\s*\n", "\n", body).strip()
    return "" if not body else "\n$$\n" + body + "\n$$\n"


def fix_math(md: str) -> str:
    md = md.replace("\\bm{", "\\boldsymbol{")
    md = re.sub(r"\\label\{[^}]*\}", "", md)
    md = re.sub(r"\\(?:nonumber|notag)", "", md)
    md = re.sub(r"\\tag\{[^}]*\}", "", md)
    for env in MATH_ENVS:
        md = md.replace("\\begin{%s}" % env, "").replace("\\end{%s}" % env, "")
    for env in ALIGN_ENVS:
        md = md.replace("\\begin{%s}" % env, "\\begin{aligned}")
        md = md.replace("\\end{%s}" % env, "\\end{aligned}")
    md = re.sub(r"\$\$(.+?)\$\$", _clean_block, md, flags=re.S)
    md = re.sub(r"\$\$\s*\$\$", "", md)
    # spans and text-only macros
    md = re.sub(r"\[([^\]\n]+)\]\{\.smallcaps\}", r"\1", md)
    md = re.sub(r"\[([^\]\n]+)\]\{\.nocase\}", r"\1", md)
    md = re.sub(r"\\(?:textsc|textrm|textsf)\{([^{}]*)\}", r"\\text{\1}", md)
    # citations and refs
    md = re.sub(r"\[@([^\]]+)\]", r"[\1]", md)
    md = re.sub(r"\[\[(eq:[^\]]+)\]\]", r"[\1]", md)
    # pandoc fenced divs around tables/figure notes
    md = re.sub(r"^:::.*$", "", md, flags=re.M)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for arch in sorted(SRC.glob("*.tar.gz")):
        pid = arch.name.removesuffix(".tar.gz")
        dest = SRC / pid
        if not dest.exists():
            extract(arch, dest)
        main_tex = find_main(dest)
        if main_tex is None:
            print(f"{pid}: no tex", flush=True)
            continue
        expanded = main_tex.with_name("_expanded.tex")
        expanded.write_text(expand(main_tex), encoding="utf-8")
        md = OUT / f"{pid}.md"
        proc = subprocess.run(
            [str(PANDOC), str(expanded), "-f", "latex", "-t", "markdown",
             "--wrap=none", "--mathjax", "-o", str(md)],
            capture_output=True, text=True)
        if md.exists():
            md.write_text(fix_math(md.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"{pid}: rc={proc.returncode} size={md.stat().st_size if md.exists() else 0}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
