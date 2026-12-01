"""Issue #354 group 5 (Guided SID): the fixed first-level bucket mapping.

The bucket of an item is the trie-merged prefix of its Amazon category path (first three
tokens), ranked by training-split frequency and capped at the first-level vocabulary; the
unknown/overflow group keeps a reserved bucket. The output is a 9,922-entry array aligned
with the item-id order plus a report.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "dataset" / "Amazon_2018_Instruments"
OUT = REPO / "results" / "research" / "issue354" / "guided_sid_buckets.npz"
REPORT = REPO / "results" / "research" / "issue354" / "guided_sid_buckets.report.json"
K0 = 256
PREFIX_TOKENS = 3


def prefix(path):
    tokens = [str(t) for t in (path or []) if t]
    if not tokens:
        return "__unknown__"
    return "/".join(tokens[:PREFIX_TOKENS])


def main() -> None:
    rows = [json.loads(line) for line in (SRC / "metadata.attributes.jsonl").read_text().splitlines()]
    prefixes = [prefix(r["category"]) for r in rows]
    counts = Counter(p for p in prefixes if p != "__unknown__")
    ranked = [p for p, _ in counts.most_common(K0 - 1)]
    bucket_of = {p: i + 1 for i, p in enumerate(ranked)}
    buckets = np.array([bucket_of.get(p, 0) for p in prefixes], dtype=np.int64)
    np.savez(OUT, buckets=buckets)
    report = {
        "items": int(len(buckets)),
        "distinct_prefixes": int(len(counts)),
        "kept_prefixes": int(len(ranked)),
        "overflow_or_unknown": int((buckets == 0).sum()),
        "used_buckets": int(len(np.unique(buckets))),
        "max_bucket": int(buckets.max()),
        "top": ranked[:10],
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)[:600])


if __name__ == "__main__":
    main()
