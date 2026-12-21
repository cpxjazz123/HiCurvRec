#!/usr/bin/env python3
"""Collect Stage4 results and paired comparisons for issue #1206."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/research/rq2_continuous_fusion"
ARMS = {
    "G_full": "TIGER_2018_motifgraphsid_G_full_rq",
    "G_uniform": "TIGER_2018_motifgraphsid_G_uniform_rq",
    "G": "TIGER_2018_motifgraphsid_G_continuous_rq",
    "G1_uniform": "TIGER_2018_motifgraphsid_G1_uniform_rq",
    "G1": "TIGER_2018_motifgraphsid_G1_rq",
    "G2": "TIGER_2018_motifgraphsid_G2_rq",
    "G1_G2": "TIGER_2018_motifgraphsid_G1_G2_rq",
}
EXPECTED_LAYOUT = {
    "G_full": (790, 789),
    "G_uniform": (791, 790),
    "G": (784, 783),
    "G1_uniform": (793, 792),
    "G1": (782, 781),
    "G2": (791, 790),
    "G1_G2": (786, 785),
}
EXPECTED_SID = {
    "G_full": "0ffca231021d867823a2b6f40e2febbdefb7a27ca80bb5ab409681e9249e131a",
    "G_uniform": "7a67459e16696e500bc3df5911ffaaf65889e48d555199b07095a4cb772d6fb0",
    "G": "f76f28a1dec90c437a20d9571f85ff646cefb1387992cd56051ee818bc48eed9",
    "G1_uniform": "9285d3372389fd427637fb80aa87db8005d92bd2408d0039a701774e50f3998f",
    "G1": "f5b41811614e546d9413e8fb9f0f2295cb296be8d58dd18c6d346d5242300269",
    "G2": "bab8051366b1a17f07a628128b60806862b54047f865068edb2c3ca5ff8bfd09",
    "G1_G2": "fcc7bf900862fc7f00f3087f62de8f60ad3cd65c8276870c23e89fb73c7f7b2f",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def latest_test_final(name: str) -> tuple[Path, dict]:
    arm = ARMS[name]
    root = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments"
    candidates = []
    for path in root.glob("*/test_final.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        cfg = data.get("stage3_input_config") or {}
        expected_vocab, expected_eos = EXPECTED_LAYOUT[name]
        if int(cfg.get("vocab_size", -1)) != expected_vocab or int(cfg.get("eos_token_id", -1)) != expected_eos:
            continue
        if data.get("sid_sha256") != EXPECTED_SID[name]:
            continue
        candidates.append((path.stat().st_mtime, path, data))
    if not candidates:
        raise FileNotFoundError(f"no layout-793 test_final for {name} under {root}")
    _, path, data = sorted(candidates, key=lambda item: item[0])[-1]
    return path, data


def mcnemar_and_bootstrap(a: np.ndarray, b: np.ndarray, *, seed: int = 42, reps: int = 4000) -> dict:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    plus = int(np.sum(a & ~b))
    minus = int(np.sum(~a & b))
    discordant = plus + minus
    p = 1.0 if discordant == 0 else float(binomtest(plus, discordant, 0.5).pvalue)
    n = a.size
    delta = float(np.mean(a) - np.mean(b))
    rng = np.random.default_rng(int(seed))
    probs = [plus / n, minus / n, (n - plus - minus) / n]
    counts = rng.multinomial(n, probs, size=int(reps))
    boot = 100.0 * (counts[:, 0] - counts[:, 1]) / n
    return {
        "hits_a": int(a.sum()),
        "hits_b": int(b.sum()),
        "a_only": plus,
        "b_only": minus,
        "delta_pp": delta * 100.0,
        "mcnemar_exact_p": p,
        "bootstrap_ci95_pp": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "bootstrap_reps": int(reps),
        "bootstrap_seed": int(seed),
    }


def main() -> None:
    results = {"arms": {}, "comparisons": {}, "all_pairwise_r10": {}}
    hits = {}
    for name in ARMS:
        path, data = latest_test_final(name)
        metrics = {k: data[k] for k in ("test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10", "n_eval")}
        cfg = data.get("stage3_input_config") or {}
        results["arms"][name] = {
            "arm": ARMS[name],
            "test_final": str(path.relative_to(ROOT)),
            "test_final_sha256": sha256(path),
            "metrics": metrics,
            "layer_hits": data.get("layer_hits"),
            "stage3_checkpoint_sha256": data.get("stage3_checkpoint_sha256"),
            "best_checkpoint": data.get("best_checkpoint"),
            "sid_sha256": data.get("sid_sha256"),
            "layout": {"vocab_size": cfg.get("vocab_size"), "eos_token_id": cfg.get("eos_token_id")},
            "completed_epochs": data.get("stage3_completed_epochs"),
            "count_only": data.get("stage3_count_only"),
        }
        npz = OUT / "per_sample" / f"{name}_top10_hits.npz"
        if npz.is_file():
            with np.load(npz, allow_pickle=False) as z:
                hits[name] = np.asarray(z["hit_top10"], dtype=bool)
    # report comparisons for every pair
    names = list(ARMS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a in hits and b in hits:
                results["all_pairwise_r10"][f"{a}_vs_{b}"] = mcnemar_and_bootstrap(hits[a], hits[b])
    pairs = [
        ("G1_uniform", "G_uniform"),
        ("G1", "G"),
        ("G1", "G1_uniform"),
        ("G2", "G"),
        ("G1_G2", "G1"),
        ("G1_G2", "G2"),
        ("G1_uniform", "G"),
        ("G1_uniform", "G_full"),
        ("G1", "G_uniform"),
        ("G1", "G_full"),
        ("G2", "G_uniform"),
        ("G2", "G_full"),
        ("G1_G2", "G_uniform"),
        ("G1_G2", "G_full"),
        ("G1_G2", "G"),
    ]
    for a, b in pairs:
        if a in hits and b in hits:
            results["comparisons"][f"{a}_vs_{b}"] = mcnemar_and_bootstrap(hits[a], hits[b])
    (OUT / "stage4_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: {"r10": v["metrics"]["test_recall@10"], "tf": v["test_final"]} for k, v in results["arms"].items()}, indent=2))


if __name__ == "__main__":
    main()
