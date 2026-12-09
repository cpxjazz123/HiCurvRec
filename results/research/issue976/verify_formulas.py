"""Block-level formula audit for the issue #958 batch (25–28).

For every display-math block in the expanded LaTeX source, normalise the same
way tex2md.fix_math does and require that normalised body to appear verbatim in
the converted Markdown. Outputs JSON with per-file matched/missing blocks.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RD = REPO / "reprodce_data"
spec = importlib.util.spec_from_file_location("conv", HERE / "convert_batch.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)

BATCH = {
    "2608.24207": "29_PRQ-KMeans",
    "2511.20673": "30_FlexCode",
    "2409.07276": "31_LAMIA",
    "2608.24176": "32_Tlow",
}
DISPLAY = r"\\begin\{(equation\*?|displaymath|align\*?|gather\*?|multline\*?|eqnarray\*?|split)\}(.*?)\\end\{\1\}"
ALT = {"align": "aligned", "align*": "aligned", "gather": "aligned",
       "gather*": "aligned", "multline": "aligned", "multline*": "aligned",
       "eqnarray": "aligned", "eqnarray*": "aligned", "split": "aligned"}


def norm(body: str) -> str:
    body = body.replace("\\bm{", "\\boldsymbol{")
    body = re.sub(r"\\textsc\{([^{}]*)\}", r"\\text{\1}", body)
    body = body.replace("\\argmin", "\\mathop{\\mathrm{arg\\,min}}")
    body = re.sub(r"\\label\{[^}]*\}", "", body)
    body = re.sub(r"\\(?:nonumber|notag)", "", body)
    body = re.sub(r"\\tag\{[^}]*\}", "", body)
    for env in ("equation", "equation*", "displaymath"):
        body = body.replace("\\begin{%s}" % env, "").replace("\\end{%s}" % env, "")
    for env, repl in ALT.items():
        body = body.replace("\\begin{%s}" % env, "\\begin{%s}" % repl)
        body = body.replace("\\end{%s}" % env, "\\end{%s}" % repl)
    return " ".join(body.split())


def main() -> int:
    out = {}
    for pid, name in BATCH.items():
        root = RD / "src" / pid
        main_tex = conv.find_main(root)
        tex = conv.expand_tex(main_tex, root)
        md_raw = (RD / "md" / f"{name}.md").read_text(encoding="utf-8")
        md_norm = norm("\n".join(
            ln for ln in md_raw.splitlines()
            if not ln.lstrip().startswith("%")))
        records = []
        commented = 0
        for m in re.finditer(DISPLAY, tex, re.S):
            raw = m.group(2)
            live = "\n".join(ln for ln in raw.splitlines()
                             if not ln.lstrip().startswith("%"))
            if not live.strip():
                commented += 1
                continue
            body = norm(live)
            if not body:
                commented += 1
                continue
            label = re.search(r"\\label\{([^}]+)\}", m.group(2))
            ok = body in md_norm
            records.append({"label": label.group(1) if label else None,
                            "matched": ok, "prefix": body[:120]})
        out[name] = {"arxiv": pid, "main_tex": str(main_tex.relative_to(root)),
                     "display_blocks": len(records),
                     "matched": sum(r["matched"] for r in records),
                     "commented_blocks": commented,
                     "blocks": records}
        print(f"{name}: {out[name]['matched']}/{len(records)} display blocks verbatim in md")
        for r in records:
            if not r["matched"]:
                print("  MISS", r["label"], r["prefix"][:100])
    dest = HERE / "FORMULA_CHECK.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", dest.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
