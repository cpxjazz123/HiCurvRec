"""Convert the issue #958 arXiv e-prints (25–28) to Markdown.

Reuses reprodce_data/tex2md.py (pandoc 3.14, exact LaTeX math) but only for the
four new arXiv ids, so existing papers_tex outputs are left untouched.

One local difference from tex2md.expand: nested ``\\input`` names are resolved
against the including file's directory *and* the main-tex root, because PAT
nests a root-relative include inside content/main_content.tex.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RD = REPO / "reprodce_data"
sys.path.insert(0, str(RD))
import tex2md  # noqa: E402

BATCH = {
    "2612.08742": "25_PAT",
    "2604.26427": "26_CARD",
    "2506.16683": "27_SimCIT",
    "2610.01533": "28_GrIS",
}


def find_main(root: Path) -> Path | None:
    """Largest .tex carrying \\documentclass, ignoring the scratch expansion."""
    cands = [p for p in root.rglob("*.tex")
             if p.name != "_expanded_issue958.tex"]
    docs = [p for p in cands
            if "\\documentclass" in p.read_text(errors="ignore")]
    pool = docs or cands
    return max(pool, key=lambda p: p.stat().st_size) if pool else None


def expand_tex(path: Path, root: Path, seen: set[Path] | None = None,
               depth: int = 0) -> str:
    seen = seen or set()
    path = path.resolve()
    if path in seen or depth > 12:
        return ""
    seen.add(path)
    text = path.read_text(errors="ignore")

    def repl(m: re.Match[str]) -> str:
        name = m.group(1).strip()
        cands = []
        for base in (path.parent, root):
            cands += [base / name, base / (name + ".tex")]
        for cand in cands:
            if cand.is_file():
                return expand_tex(cand, root, seen, depth + 1)
        return ""

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", repl, text)


def main() -> int:
    (RD / "papers_tex").mkdir(exist_ok=True)
    (RD / "md").mkdir(exist_ok=True)
    for pid, name in BATCH.items():
        arch = RD / "src" / f"{pid}.tar.gz"
        dest = RD / "src" / pid
        if not dest.exists():
            tex2md.extract(arch, dest)
        main_tex = find_main(dest)
        if main_tex is None:
            print(f"{pid}: no main tex", flush=True)
            return 1
        expanded = dest / "_expanded_issue958.tex"
        expanded.write_text(expand_tex(main_tex, dest), encoding="utf-8")
        out = RD / "papers_tex" / f"{pid}.md"
        try:
            proc = subprocess.run(
                [str(tex2md.PANDOC), str(expanded), "-f", "latex",
                 "-t", "markdown", "--wrap=none", "--mathjax", "-o", str(out)],
                capture_output=True, text=True)
        finally:
            expanded.unlink(missing_ok=True)
        if proc.returncode != 0 or not out.exists():
            print(f"{pid}: pandoc failed rc={proc.returncode}\n"
                  f"{proc.stderr[-2000:]}", flush=True)
            return 1
        out.write_text(tex2md.fix_math(out.read_text(encoding="utf-8")),
                       encoding="utf-8")
        target = RD / "md" / f"{name}.md"
        shutil.copyfile(out, target)
        print(f"{pid} -> papers_tex/{pid}.md + md/{name}.md "
              f"({target.stat().st_size} bytes, "
              f"main={main_tex.relative_to(dest)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
