"""Record SHA-256 provenance for the issue #976 paper batch."""
from __future__ import annotations
import hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RD = REPO / "reprodce_data"
BATCH = [
    ("2608.24207", "29_PRQ-KMeans", "PRQ-KMeans", "arXiv:2608.24207v2"),
    ("2511.20673", "30_FlexCode", "FlexCode", "arXiv:2511.20673v1"),
    ("2409.07276", "31_LAMIA", "LAMIA", "arXiv:2409.07276v3"),
    ("2608.24176", "32_Tlow", "Tlow", "arXiv:2608.24176v1"),
]
def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
def tree_digest(root: Path):
    entries = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            entries.append(f"{p.relative_to(root)}\0{sha(p)}")
    return hashlib.sha256("\n".join(entries).encode()).hexdigest(), len(entries)
def main() -> int:
    fc = json.loads((HERE / "FORMULA_CHECK.json").read_text())
    papers = {}
    for pid, name, label, version in BATCH:
        pdf = RD / "papers" / f"{name}.pdf"; md = RD / "md" / f"{name}.md"
        archive = RD / "src" / f"{pid}.tar.gz"; src = RD / "src" / pid
        digest, files = tree_digest(src)
        papers[name] = {
            "arxiv": pid, "version": version, "label": label,
            "pdf": {"path": str(pdf.relative_to(REPO)), "bytes": pdf.stat().st_size, "sha256": sha(pdf)},
            "md": {"path": str(md.relative_to(REPO)), "bytes": md.stat().st_size, "sha256": sha(md)},
            "source_archive": {"path": str(archive.relative_to(REPO)), "bytes": archive.stat().st_size, "sha256": sha(archive)},
            "source_dir": {"path": str(src.relative_to(REPO)), "files": files, "tree_sha256": digest},
            "papers_tex": {"path": f"reprodce_data/papers_tex/{pid}.md",
                           "bytes": (RD / "papers_tex" / f"{pid}.md").stat().st_size,
                           "sha256": sha(RD / "papers_tex" / f"{pid}.md")},
            "formula_check": {"display_blocks": fc[name]["display_blocks"],
                              "matched": fc[name]["matched"],
                              "commented_blocks": fc[name].get("commented_blocks", 0)},
        }
    head = subprocess.run(["git", "-C", str(RD / "code/Tlow"), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    code = {"Tlow": {"repo": "https://github.com/wjjln/Tlow", "head": head,
                     "expected": "a4852bc12321acaa8240123f627437e255132131",
                     "match": head == "a4852bc12321acaa8240123f627437e255132131",
                     "path": "reprodce_data/code/Tlow"}}
    searches = {
        "date_utc": "2026-12-09",
        "method": "arXiv LaTeX source URL scan + GitHub REST search/repositories",
        "queries": [
            {"q": "PRQ-KMeans", "total": 1, "repos": ["simonxue/PRQ-KMeans"],
             "note": "third-party independent implementation; its README explicitly says the paper has no official open source"},
            {"q": "\"projection residual quantization\"", "total": 0},
            {"q": "FlexCode generative recommendation", "total": 0},
            {"q": "dual codebook generative recommendation", "total": 0},
            {"q": "\"Semantics Meet Signals\"", "total": 0},
            {"q": "LAMIA item palette recommendation", "total": 0},
            {"q": "\"Learning Multi-Aspect Item Palette\"", "total": 0},
        ],
        "latex_url_scan": {
            "29_PRQ-KMeans": "no code URL",
            "30_FlexCode": "no code URL",
            "31_LAMIA": "no code URL",
            "32_Tlow": "main.tex declares https://github.com/wjjln/Tlow",
        },
    }
    out = {"schema": "genrec.paper_ingest/1", "issue": 976,
           "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "papers": papers, "code": code, "searches": searches,
           "formula_check_json": "results/research/issue976/FORMULA_CHECK.json",
           "check_md_log": "results/research/issue976/CHECK_MD.log"}
    dest = HERE / "VERIFY.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", dest.relative_to(REPO))
    for name, p in papers.items():
        print(name, p["md"]["sha256"][:12], p["pdf"]["sha256"][:12],
              p["source_archive"]["sha256"][:12], f"files={p['source_dir']['files']}",
              f"formulas={p['formula_check']['matched']}/{p['formula_check']['display_blocks']}")
    print("Tlow", head, "match" if code["Tlow"]["match"] else "MISMATCH")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
