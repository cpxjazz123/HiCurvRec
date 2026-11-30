"""Issue #333: does the random-replacement recall gain survive a second matched table?"""
from __future__ import annotations

import json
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
        loaded[name] = load_hits(REPO / run_dir)
    reference = loaded["weighted"][0]
    for name, (rows, _) in loaded.items():
        assert np.array_equal(rows, reference), f"row misalignment: {name}"
    hits = {name: h.astype(np.float64) for name, (_, h) in loaded.items()}
    report = {"seed": seed_name, "arms": {n: float(h.mean()) for n, h in hits.items()}}
    for label, other in (("weighted_vs_new_random", "candidate"),
                          ("weighted_vs_old_random", "old_random"),
                          ("new_vs_old_random", "old_random")):
        diff = hits["weighted"] - hits[other] if label.startswith("weighted") else hits["candidate"] - hits[other]
        lo, hi = bootstrap_ci(diff, SEED)
        rng = np.random.default_rng(SEED)
        means = np.asarray([float(diff[rng.integers(0, len(diff), len(diff))].mean())
                            for _ in range(BOOTSTRAP)])
        report[label] = {"delta": float(diff.mean()), "ci95": [lo, hi],
                         "positive": bool(lo > 0), "p": float((means <= 0).mean())}
    for historical in ("unweighted", "cooccur"):
        d = hits["weighted"] - hits[historical]
        report["historical_" + historical] = {"delta": float(d.mean()),
                                              "ci95": list(bootstrap_ci(d, SEED))}
    return report


def main() -> int:
    report = {"schema": "genrec.issue333.eval/1", "bootstrap": BOOTSTRAP, "seed": SEED}
    for name in ("SEED42", "SEED43"):
        runs = json.load(open(OUT / f"RUNS_333_{name}.json"))
        report[name] = run(name, runs)
    (OUT / "EVAL_333.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
