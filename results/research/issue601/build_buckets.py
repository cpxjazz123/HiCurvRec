"""Issue 601: build the Guided SID first-code mapping from the full category paths.

The mapping is fitted on the training-side items only (no validation/test
interactions are read). The full normalised category paths form a frequency
prefix tree; the non-empty buckets use at most 255 codes (index 0 is reserved
for the missing bucket). When the leaves exceed the budget, the parent with the
lowest child frequency is merged bottom-up by combining its two lowest-frequency
mergeable child leaves, remembering the members and the common prefix; ties are
resolved by the lexicographic path order. Unseen non-empty paths fall back to the
highest-frequency fitted bucket under the longest shared prefix (or the missing
bucket when no category prefix is shared).

Usage: python3 results/research/issue601/build_buckets.py
Outputs: results/research/issue354/guided_sid_buckets.npz
"""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "research" / "issue354" / "guided_sid_buckets.npz"
ATTR = REPO / "dataset" / "Amazon_2018_Instruments" / "metadata.attributes.jsonl"
TRAIN = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
ITEMS = REPO / "results" / "stage0_build_parquet_2018" / "items.parquet"
BUDGET = 255


def _normalise_segment(segment: str) -> str:
    """Issue 614: deterministic HTML-entity decoding before any counting."""
    return html.unescape(segment).strip()


def load_paths() -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    with ATTR.open() as f:
        for line in f:
            d = json.loads(line)
            paths.append(tuple(_normalise_segment(str(x)) for x in (d.get("category") or [])))
    return paths


def train_item_ids() -> np.ndarray:
    train = pd.read_parquet(TRAIN)
    # The training-side item set follows the trainer's definition.
    return np.unique(train["target"].to_numpy(dtype=np.int64))


def merge_to_budget(buckets: list[dict]) -> list[dict]:
    """Merge the two lowest direct child buckets under a parent, bottom-up.

    ``buckets`` items are ``{path: representative node, members: set of original
    paths, freq: int}``. The parent's own bucket is never folded in unless it is
    one of the two selected children; the members always keep their original
    paths. Ties follow the lexicographic path order.
    """
    buckets = [dict(b) for b in buckets]

    def promote_ready() -> bool:
        promoted = False
        for depth in range(16, 0, -1):
            for b in buckets:
                pos = b["pos"]
                if not pos or len(pos) != depth:
                    continue
                under = [x for x in buckets
                         if any(m[:len(pos)] == pos for m in x["members"])]
                if len(under) == 1:
                    b["pos"] = pos[:-1]
                    promoted = True
        return promoted

    while len(buckets) > BUDGET:
        # Issue 608: qualified subtree promotions take effect before each global
        # lowest-frequency sibling selection.
        promote_ready()
        # Issue 605: the bucket carries an explicit tree position (``pos``)
        # separate from its semantic prefix and member set. A merge happens only
        # among the sibling buckets at the same position and the merged bucket
        # STAYS at that position; the position is promoted to the parent only
        # when the whole subtree has collapsed into a single bucket.
        groups: dict[tuple[str, ...], list[int]] = {}
        for i, b in enumerate(buckets):
            groups.setdefault(b["pos"], []).append(i)
        best = None
        for pos, kids in groups.items():
            if len(kids) < 2:
                continue
            kids_sorted = sorted(kids, key=lambda i: (buckets[i]["freq"], buckets[i]["path"]))
            score = (buckets[kids_sorted[0]]["freq"], pos)
            if best is None or score < best[0]:
                best = (score, pos, kids_sorted)
        if best is not None:
            _, pos, kids = best
            a, b = kids[0], kids[1]
            merged = {
                "pos": pos,
                "path": pos,
                "members": buckets[a]["members"] | buckets[b]["members"],
                "freq": buckets[a]["freq"] + buckets[b]["freq"],
            }
            for i in sorted([a, b], reverse=True):
                buckets.pop(i)
            buckets.append(merged)
        else:
            if not promote_ready():
                break
    return buckets


def main() -> None:
    paths = load_paths()
    train_ids = train_item_ids()
    n_items = len(paths)
    assert n_items == 9922, n_items
    freq = Counter()
    for i in train_ids.tolist():
        if 0 <= i < n_items and paths[i]:
            freq[paths[i]] += 1
    # Issue 617: a category that is a strict prefix of another training path is a
    # terminal child under its own node; pure leaves hang under their parent.
    seen = set(freq)
    buckets = []
    for p, f in freq.items():
        has_desc = any(o != p and o[:len(p)] == p for o in seen)
        pos = p if has_desc else p[:-1]
        buckets.append({"pos": pos, "path": p, "members": {p}, "freq": f})
    buckets = merge_to_budget(buckets)
    buckets.sort(key=lambda b: (b["path"], min(b["members"])))
    code_of: dict[tuple[str, ...], int] = {}
    for idx, b in enumerate(buckets):
        for member in b["members"]:
            code_of[member] = idx + 1
    counts = [b["freq"] for b in buckets]
    fit_paths = sorted(freq)

    def fitted_code(path: tuple[str, ...]) -> int:
        if not path:
            return 0
        if path in code_of:
            return code_of[path]
        # Issue 611: for unseen non-empty paths, aggregate the training member
        # frequencies per final bucket under the longest shared prefix and pick
        # the bucket with the highest aggregate (ties by the fixed code order).
        for depth in range(len(path), 0, -1):
            prefix = path[:depth]
            cands = [b for b in fit_paths if b[:depth] == prefix]
            if cands:
                agg: dict[int, int] = {}
                for nm in cands:
                    c = code_of[nm]
                    agg[c] = agg.get(c, 0) + freq[nm]
                return min(agg, key=lambda c: (-agg[c], c))
        return 0

    item_codes = np.array([fitted_code(p) for p in paths], dtype=np.int64)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        buckets=item_codes,
        codes=np.array([b["path"] for b in buckets], dtype=object),
        counts=np.array(counts, dtype=np.int64),
    )
    nonempty = int((item_codes > 0).sum())
    print(f"saved {OUT}")
    print(f"buckets={len(buckets)} nonempty_items={nonempty} items={n_items} budget={BUDGET}")


if __name__ == "__main__":
    main()
