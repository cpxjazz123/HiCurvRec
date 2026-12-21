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
DYNAMIC_ARMS = ["G_uniform", "G1_uniform", "G1", "G2", "G1_G2"]
NEW_ARMS = ["G1_uniform", "G1", "G2", "G1_G2"]
MISSING_NATIVE_DYNAMIC = ["G_full", "G"]
FIXED_REFERENCE_LAYOUT = {"G_full": (791, 790), "G": (791, 790)}
# Existing per-sample arrays from rq2_continuous (same 24,772 test events).
CONTROL_PER_SAMPLE = {
    "G_full": ROOT / "results/research/rq2_continuous/per_sample/full_graph_top10_hits.npz",
    "G_uniform": ROOT / "results/research/rq2_continuous/per_sample/uniform_fusion_top10_hits.npz",
    "G": ROOT / "results/research/rq2_continuous/per_sample/task_fusion_top10_hits.npz",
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


def _latest_test_final(name: str, layout: tuple[int, int]) -> tuple[Path, dict]:
    arm = ARMS[name]
    root = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments"
    candidates = []
    expected_vocab, expected_eos = layout
    for path in root.glob("*/test_final.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        cfg = data.get("stage3_input_config") or {}
        if int(cfg.get("vocab_size", -1)) != expected_vocab or int(cfg.get("eos_token_id", -1)) != expected_eos:
            continue
        if data.get("sid_sha256") != EXPECTED_SID[name]:
            continue
        candidates.append((path.stat().st_mtime, path, data))
    if not candidates:
        raise FileNotFoundError(f"no test_final for {name} layout={layout} under {root}")
    _, path, data = sorted(candidates, key=lambda item: item[0])[-1]
    return path, data


def latest_test_final(name: str) -> tuple[Path, dict]:
    return _latest_test_final(name, EXPECTED_LAYOUT[name])


def latest_fixed_reference(name: str) -> tuple[Path, dict]:
    return _latest_test_final(name, FIXED_REFERENCE_LAYOUT[name])


def load_hits(name: str) -> np.ndarray | None:
    local = OUT / "per_sample" / f"{name}_top10_hits.npz"
    path = local if local.is_file() else CONTROL_PER_SAMPLE.get(name)
    if path is None or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["hit_top10"], dtype=bool)


def mcnemar_and_bootstrap(a: np.ndarray, b: np.ndarray, *, seed: int = 42, reps: int = 4000) -> dict:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"hit vector shape mismatch: {a.shape} vs {b.shape}")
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
        "n": int(n),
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


def _arm_record(path: Path, data: dict, *, protocol: str) -> dict:
    metrics = {k: data[k] for k in ("test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10", "n_eval")}
    cfg = data.get("stage3_input_config") or {}
    return {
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
        "protocol": protocol,
    }


def main() -> None:
    results = {
        "arms": {},
        "fixed_reference_controls": {},
        "missing_native_dynamic": {},
        "comparisons": {},
        "cross_protocol_fixed_ref_comparisons": {},
        "all_pairwise_dynamic": {},
    }
    hits: dict[str, np.ndarray] = {}
    for name in DYNAMIC_ARMS:
        path, data = latest_test_final(name)
        rec = _arm_record(path, data, protocol="dynamic_vocab")
        rec["arm"] = ARMS[name]
        rec["layout_is_native_dynamic"] = True
        results["arms"][name] = rec
        h = load_hits(name)
        if h is not None:
            hits[name] = h

    for name in MISSING_NATIVE_DYNAMIC:
        ev, ee = EXPECTED_LAYOUT[name]
        results["missing_native_dynamic"][name] = {
            "expected_native_layout": {"vocab_size": ev, "eos_token_id": ee},
            "status": "missing_native_dynamic; old control not retrained per issue scope",
        }
        path, data = latest_fixed_reference(name)
        rec = _arm_record(path, data, protocol="fixed_reference_791_790")
        rec["arm"] = ARMS[name]
        rec["note"] = "read-only existing 791/790 result; fixed-layout reference, not same-protocol dynamic control"
        results["fixed_reference_controls"][name] = rec
        h = load_hits(name)
        if h is not None:
            hits[name] = h

    dyn_names = list(DYNAMIC_ARMS)
    for i, a in enumerate(dyn_names):
        for b in dyn_names[i + 1:]:
            if a in hits and b in hits:
                results["all_pairwise_dynamic"][f"{a}_vs_{b}"] = mcnemar_and_bootstrap(hits[a], hits[b])

    pairs = [
        ("G1_uniform", "G_uniform"),
        ("G1", "G1_uniform"),
        ("G1", "G_uniform"),
        ("G2", "G_uniform"),
        ("G2", "G1_uniform"),
        ("G1_G2", "G1"),
        ("G1_G2", "G2"),
        ("G1_G2", "G1_uniform"),
        ("G1_G2", "G_uniform"),
    ]
    for a, b in pairs:
        if a in hits and b in hits:
            results["comparisons"][f"{a}_vs_{b}"] = mcnemar_and_bootstrap(hits[a], hits[b])

    for new in NEW_ARMS:
        for ref in MISSING_NATIVE_DYNAMIC:
            if new in hits and ref in hits:
                results["cross_protocol_fixed_ref_comparisons"][f"{new}_vs_{ref}_fixed791"] = mcnemar_and_bootstrap(
                    hits[new], hits[ref]
                )

    (OUT / "stage4_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "dynamic": {k: {"r10": v["metrics"]["test_recall@10"], "tf": v["test_final"]} for k, v in results["arms"].items()},
                "fixed_reference": {
                    k: {"r10": v["metrics"]["test_recall@10"], "tf": v["test_final"]}
                    for k, v in results["fixed_reference_controls"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
