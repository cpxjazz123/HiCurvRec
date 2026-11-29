"""Issue #332: weighted curvature vs the budget-matched random replacement control."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
BOOTSTRAP = 2000
SEED = 42


def load_hits(run_dir: Path):
    hits, rows = [], []
    with (Path(run_dir) / "predictions" / "rank0.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            items = [int(entry["item"]) for entry in record["topk"]]
            hits.append(int(int(record["target_item"]) in items[:10]))
            rows.append(int(record["global_row"]))
    return np.asarray(rows), np.asarray(hits, dtype=np.int64)


def bootstrap_ci(diff: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.asarray([float(diff[rng.integers(0, len(diff), len(diff))].mean())
                        for _ in range(BOOTSTRAP)])
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run(seed_name: str, runs: dict[str, str]) -> dict:
    loaded = {}
    for name, run_dir in runs.items():
        rows, hits = load_hits(REPO / run_dir)
        loaded[name] = (rows, hits)
    reference = loaded["weighted"][0]
    for name, (rows, _) in loaded.items():
        assert np.array_equal(rows, reference), f"row misalignment: {name}"
    weighted = loaded["weighted"][1].astype(np.float64)
    report = {"seed": seed_name, "arms": {n: float(h.mean())
                                          for n, (_, h) in loaded.items()}}
    control = loaded["candidate"][1].astype(np.float64)
    diff = weighted - control
    lo, hi = bootstrap_ci(diff, SEED)
    rng = np.random.default_rng(SEED)
    means = np.asarray([float(diff[rng.integers(0, len(diff), len(diff))].mean())
                        for _ in range(BOOTSTRAP)])
    p = float((means <= 0).mean())
    report["primary"] = {"comparison": "weighted_vs_random",
                         "delta": float(diff.mean()), "ci95": [lo, hi],
                         "positive": bool(lo > 0), "p": p}
    for historical in ("unweighted", "cooccur"):
        other = loaded[historical][1].astype(np.float64)
        d = weighted - other
        report["historical_" + historical] = {"delta": float(d.mean()),
                                              "ci95": list(bootstrap_ci(d, SEED))}
    return report


def main() -> int:
    report = {"schema": "genrec.issue332.eval/1", "bootstrap": BOOTSTRAP, "seed": SEED}
    for name in ("SEED42", "SEED43"):
        runs = json.load(open(OUT / f"RUNS_332_{name}.json"))
        report[name] = run(name, runs)
    order = sorted(("SEED42", "SEED43"),
                   key=lambda s: report[s]["primary"]["p"])
    p_values = {s: report[s]["primary"]["p"] for s in order}
    for rank, s in enumerate(order):
        report[s]["primary"]["p_holm"] = min(1.0, p_values[s] * (2 - rank))
    (OUT / "EVAL_332.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
