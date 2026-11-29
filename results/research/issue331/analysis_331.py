"""Issue #330: paired Recall@10 (candidate vs the unweighted curvature / co-occurrence controls)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
BOOTSTRAP = 2000
SEED = 42


def load_hits(run_dir: Path):
    import json as _json
    predictions = Path(run_dir) / "predictions" / "rank0.jsonl"
    hits = []
    rows = []
    with predictions.open() as handle:
        for line in handle:
            record = _json.loads(line)
            items = [int(entry["item"]) for entry in record["topk"]]
            target = int(record["target_item"])
            hits.append(int(target in items[:10]))
            rows.append(int(record["global_row"]))
    return np.asarray(rows), np.asarray(hits, dtype=np.int64)


def bootstrap_ci(diff: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        means.append(float(diff[idx].mean()))
    means = np.asarray(means)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main(runs: dict[str, str]) -> int:
    report = {"schema": "genrec.issue331.eval/1", "bootstrap": BOOTSTRAP, "seed": SEED}
    loaded = {}
    for name, run_dir in runs.items():
        rows, hits = load_hits(REPO / run_dir)
        loaded[name] = (rows, hits)
        report[name] = {"n": int(len(hits)), "recall10": float(hits.mean())}
    # align by global_row
    reference = loaded["candidate"][0]
    for name, (rows, hits) in loaded.items():
        assert np.array_equal(rows, reference), f"row misalignment: {name}"
    base = loaded["candidate"][1]
    report["comparisons"] = {}
    p_values = {}
    for control in ("unweighted_curv", "cooccur"):
        control_hits = loaded[control][1]
        diff = base.astype(np.float64) - control_hits.astype(np.float64)
        lo, hi = bootstrap_ci(diff, SEED)
        report["comparisons"][control] = {"delta": float(diff.mean()), "ci95": [lo, hi],
                                          "positive": bool(lo > 0),
                                          "n": int(len(diff))}
        # one-sided bootstrap p (P(diff <= 0))
        rng = np.random.default_rng(SEED)
        means = np.asarray([float(diff[rng.integers(0, len(diff), len(diff))].mean())
                            for _ in range(BOOTSTRAP)])
        p_values[control] = float((means <= 0).mean())
    # Holm over the two confirmatory comparisons
    order = sorted(p_values, key=lambda k: p_values[k])
    m = len(order)
    adjusted = {}
    for rank, control in enumerate(order):
        adjusted[control] = min(1.0, p_values[control] * (m - rank))
    report["holm"] = {k: {"p": p_values[k], "p_holm": adjusted[k]} for k in p_values}
    (OUT / "EVAL_331.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    import sys
    runs = json.load(open(OUT / "RUNS_331.json"))
    raise SystemExit(main(runs))
