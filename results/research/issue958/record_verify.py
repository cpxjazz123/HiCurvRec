"""Record SHA-256 provenance for the issue #958 paper batch."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RD = REPO / "reprodce_data"

BATCH = [
    ("2612.08742", "25_PAT", "PAT", "arXiv:2612.08742v1"),
    ("2604.26427", "26_CARD", "CARD", "arXiv:2604.26427v1"),
    ("2506.16683", "27_SimCIT", "SimCIT", "arXiv:2506.16683v1"),
    ("2610.01533", "28_GrIS", "GrIS", "arXiv:2610.01533v1"),
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: Path) -> tuple[str, int]:
    entries = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            entries.append(f"{p.relative_to(root)}\0{sha(p)}")
    return hashlib.sha256("\n".join(entries).encode()).hexdigest(), len(entries)


def main() -> int:
    fc = json.loads((HERE / "FORMULA_CHECK.json").read_text())
    papers = {}
    for pid, name, label, version in BATCH:
        pdf = RD / "papers" / f"{name}.pdf"
        md = RD / "md" / f"{name}.md"
        archive = RD / "src" / f"{pid}.tar.gz"
        src_dir = RD / "src" / pid
        digest, files = tree_digest(src_dir)
        papers[name] = {
            "arxiv": pid,
            "version": version,
            "label": label,
            "pdf": {"path": str(pdf.relative_to(REPO)),
                    "bytes": pdf.stat().st_size, "sha256": sha(pdf)},
            "md": {"path": str(md.relative_to(REPO)),
                   "bytes": md.stat().st_size, "sha256": sha(md)},
            "source_archive": {"path": str(archive.relative_to(REPO)),
                               "bytes": archive.stat().st_size,
                               "sha256": sha(archive)},
            "source_dir": {"path": str(src_dir.relative_to(REPO)),
                           "files": files, "tree_sha256": digest},
            "papers_tex": {
                "path": f"reprodce_data/papers_tex/{pid}.md",
                "bytes": (RD / "papers_tex" / f"{pid}.md").stat().st_size,
                "sha256": sha(RD / "papers_tex" / f"{pid}.md"),
            },
            "formula_check": {
                "display_blocks": fc[name]["display_blocks"],
                "matched": fc[name]["matched"],
                "commented_blocks": fc[name].get("commented_blocks", 0),
            },
        }

    code = {}
    for name, repo, commit in [
        ("CARD", "https://github.com/HAI-UESTC/CARD",
         "b8ce0976af253a2056b11acc05617abcd9b1f0f9"),
        ("graph-informed-sids", "https://github.com/hirc-airecs/graph-informed-sids",
         subprocess.run(["git", "-C", str(RD / "code/graph-informed-sids"),
                         "rev-parse", "HEAD"], capture_output=True, text=True,
                        check=True).stdout.strip()),
    ]:
        head = subprocess.run(["git", "-C", str(RD / "code" / name),
                               "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        code[name] = {"repo": repo, "head": head, "expected": commit,
                      "match": head == commit,
                      "path": f"reprodce_data/code/{name}"}

    searches = {
        "date_utc": "2026-12-09",
        "method": "arXiv LaTeX source URL scan + GitHub REST search/repositories",
        "queries": [
            {"q": '"popularity-aware tokenization"', "total": 0},
            {"q": "PAT popularity generative recommendation", "total": 0},
            {"q": '"item tokenization" contrastive', "total": 0},
            {"q": "SimCIT", "total": 738,
             "note": "all hits unrelated (SimCity projects); no official SimCIT code"},
        ],
        "latex_url_scan": {
            "25_PAT": "no code URL",
            "26_CARD": "no code URL in LaTeX; repository supplied by issue table",
            "27_SimCIT": "only an unrelated Wi-Fi repository bib entry",
            "28_GrIS": "main.tex L526 declares github.com/hirc-airecs/graph-informed-sids",
        },
        "issue_table_corrections": [
            {"paper": "28_GrIS",
             "issue_said": "未见官方仓库",
             "observed": "paper declares a public repository; reachable and cloned"},
        ],
    }

    out = {
        "schema": "genrec.paper_ingest/1",
        "issue": 958,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "papers": papers,
        "code": code,
        "searches": searches,
        "formula_check_json": "results/research/issue958/FORMULA_CHECK.json",
        "check_md_json": "results/research/issue958/check_md.json",
    }
    dest = HERE / "VERIFY.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print("wrote", dest.relative_to(REPO))
    for name, p in papers.items():
        print(name, p["md"]["sha256"][:12], p["pdf"]["sha256"][:12],
              p["source_archive"]["sha256"][:12],
              f"src_files={p['source_dir']['files']}",
              f"formulas={p['formula_check']['matched']}/{p['formula_check']['display_blocks']}")
    for name, c in code.items():
        print(name, c["head"], "match" if c["match"] else "MISMATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
