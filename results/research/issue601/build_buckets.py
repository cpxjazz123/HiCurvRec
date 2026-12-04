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


def load_paths() -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    with ATTR.open() as f:
        for line in f:
            d = json.loads(line)
            paths.append(tuple(str(x) for x in (d.get("category") or [])))
    return paths


def train_item_ids() -> np.ndarray:
    train = pd.read_parquet(TRAIN)
    # The training-side item set follows the trainer's definition.
    return np.unique(train["target"].to_numpy(dtype=np.int64))


def merge_to_budget(leaves: dict[tuple[str, ...], int]) -> dict[tuple[str, ...], int]:
    """Merge the lowest-frequency sibling leaves until the budget is met."""
    leaves = dict(leaves)
    while len(leaves) > BUDGET:
        parents: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
        for path in leaves:
            for depth in range(1, len(path)):
                parents.setdefault(path[:depth], []).append(path)
        best = None
        for parent, kids in parents.items():
            if len(kids) < 2:
                continue
            kids_sorted = sorted(kids, key=lambda k: (leaves[k], k))
            score = (leaves[kids_sorted[0]], parent)
            if best is None or score < best[0]:
                best = (score, parent, kids_sorted)
        if best is None:
            break
        _, parent, kids_sorted = best
        a, b = kids_sorted[0], kids_sorted[1]
        # fold the two lowest child leaves into their parent bucket; if the
        # parent already holds a merged bucket its frequency joins the sum
        merged = leaves.pop(a) + leaves.pop(b) + leaves.pop(parent, 0)
        leaves[parent] = merged
    return leaves


def main() -> None:
    paths = load_paths()
    train_ids = train_item_ids()
    n_items = len(paths)
    assert n_items == 9922, n_items
    freq = Counter()
    for i in train_ids.tolist():
        if 0 <= i < n_items and paths[i]:
            freq[paths[i]] += 1
    leaves = merge_to_budget(dict(freq))
    names = sorted(leaves)
    code_of = {name: idx + 1 for idx, name in enumerate(names)}

    def fitted_code(path: tuple[str, ...]) -> int:
        if not path:
            return 0
        if path in code_of:
            return code_of[path]
        # the longest shared category prefix's highest-frequency fitted bucket
        for depth in range(len(path), 0, -1):
            prefix = path[:depth]
            cands = [name for name in names if name[:depth] == prefix]
            if cands:
                best = max(cands, key=lambda nm: (leaves[nm], nm))
                return code_of[best]
        return 0

    buckets = np.array([fitted_code(p) for p in paths], dtype=np.int64)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        buckets=buckets,
        codes=np.array(names, dtype=object),
        counts=np.array([leaves[nm] for nm in names], dtype=np.int64),
    )
    nonempty = int((buckets > 0).sum())
    print(f"saved {OUT}")
    print(f"leaves={len(names)} nonempty_items={nonempty} items={n_items} budget={BUDGET}")


if __name__ == "__main__":
    main()
