"""Join the Amazon-2018 Instruments items to their raw v2 metadata (categories/features).

Source: mcauleylab.ucsd.edu metaFiles2/meta_Musical_Instruments.json.gz (2018 v2, 120,310 items).
The repo items are synthetic ids ("i:N") whose metadata sentences start with the title, so
the join keys on the longest normalised title prefix; brand+category is the fallback.
"""
from __future__ import annotations

import gzip
import html
import json
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "dataset" / "Amazon_2018_Instruments"
META = SRC / "meta_Musical_Instruments.json.gz"
SENT = SRC / "metadata.sentence.json"
OUT = SRC / "metadata.attributes.jsonl"

PUNCT = re.compile(r"[^a-z0-9]+")


def norm(text: str) -> str:
    return PUNCT.sub(" ", html.unescape(text).lower()).strip()


def main() -> None:
    rows = []
    with gzip.open(META, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                d = json.loads(line)
            except Exception:
                continue
            rows.append({
                "asin": d.get("asin"),
                "title": d.get("title") or "",
                "brand": d.get("brand") or "",
                "category": d.get("category") or [],
                "feature": d.get("feature") or [],
                "main_cat": d.get("main_cat") or "",
                "description": d.get("description") or [],
            })
    by_prefix: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        title = norm(row["title"])
        if not title:
            continue
        by_prefix[title[:24]].append(row)
    sentences = json.loads(SENT.read_text())
    report = {"items": len(sentences), "meta_items": len(rows), "matched": 0,
              "matched_normalized": 0, "unmatched": 0, "matches": []}
    with OUT.open("w", encoding="utf-8") as sink:
        for item_id, sentence in sentences.items():
            target = norm(sentence)
            hit = None
            kind = None
            best_shared = 0
            target_tokens = target.split()
            for row in by_prefix.get(target[:24], []):
                title = norm(row["title"])
                if not title:
                    continue
                if target.startswith(title):
                    if hit is None or len(title) > len(norm(hit["title"])):
                        hit, kind = row, "exact_title"
                    continue
                title_tokens = title.split()
                shared = 0
                for a, b in zip(target_tokens, title_tokens):
                    if a != b:
                        break
                    shared += 1
                if shared >= 5 and (hit is None or kind != "exact_title"):
                    if kind is None or shared > best_shared:
                        hit, kind, best_shared = row, "token_prefix", shared
            if hit is None:
                report["unmatched"] += 1
            else:
                report["matched"] += 1
                if kind == "exact_title":
                    report["matched_normalized"] += 1
                elif kind == "token_prefix":
                    report.setdefault("matched_token_prefix", 0)
                    report["matched_token_prefix"] += 1
                report["matches"].append({"item": item_id, "asin": hit["asin"], "kind": kind})
            sink.write(json.dumps({
                "item": item_id,
                "asin": (hit or {}).get("asin"),
                "title": (hit or {}).get("title"),
                "brand": (hit or {}).get("brand"),
                "category": (hit or {}).get("category"),
                "feature": (hit or {}).get("feature"),
                "main_cat": (hit or {}).get("main_cat"),
            }, ensure_ascii=False) + "\n")
    (SRC / "metadata.attributes.report.json").write_text(json.dumps(
        {k: v for k, v in report.items() if k != "matches"}, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "matches"}, indent=2))


if __name__ == "__main__":
    main()
