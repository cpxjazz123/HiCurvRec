"""Issue #679 / CLAUDE 63: layered metrics for the authorized LETTER Stage2 SID."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_letter5_rq"
RUN = "stage2_7aec1b0671b94031ae361625af25422d"
N = 9922
SEED = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    result = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
    sid_path = result / "item_sids.json"
    d = json.loads(sid_path.read_text())
    sid = np.array([[int(d[str(i)][j]) for j in range(4)] for i in range(N)], dtype=np.int64)
    l1, l2, l3, l4 = sid[:, 0], sid[:, 1], sid[:, 2], sid[:, 3]
    c1 = np.bincount(l1, minlength=256).astype(np.float64)
    c2 = Counter(zip(l1.tolist(), l2.tolist()))
    c3 = Counter(zip(l1.tolist(), l2.tolist(), l3.tolist()))
    c4 = Counter(map(tuple, sid.tolist()))
    prefix_group = np.array([c2[(int(a), int(b))] for a, b in zip(l1, l2)], dtype=np.float64)
    joint = Counter(zip(l1.tolist(), l2.tolist(), l3.tolist()))
    total = sum(c2.values())
    h_cond = 0.0
    for (a, b), n_ab in c2.items():
        within = {v: cnt for (a2, b2, v), cnt in joint.items() if a2 == a and b2 == b}
        p = np.array(list(within.values()), dtype=np.float64) / n_ab
        h_cond += (n_ab / total) * float(-(p * np.log2(p)).sum())

    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                        if r["seen_history"] and r["target"] is not None], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    observed = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))
    al = l1[pairs[:, 0]]; tl = l1[pairs[:, 1]]
    pos_hit = float((al == tl).mean())
    negs = np.array([rng.integers(0, N) for _ in range(len(pairs))], dtype=np.int64)
    for i, (a, _t) in enumerate(pairs):
        obs = observed.get(int(a), set())
        for _ in range(100):
            if int(negs[i]) not in obs and int(negs[i]) != int(a):
                break
            negs[i] = rng.integers(0, N)
    neg_hit = float((l1[pairs[:, 0]] == l1[negs]).mean())

    entropy = {}
    for name, arr in (("l1", l1), ("l2", l2), ("l3", l3)):
        counts = np.bincount(arr, minlength=256).astype(np.float64)
        p = counts / counts.sum(); p = p[p > 0]
        entropy[name] = float(-(p * np.log2(p)).sum())

    occupancy = {}
    for name, arr in (("l1", l1), ("l2", l2), ("l3", l3), ("full", None)):
        cols = [l1, l2, l3] if arr is None else ([l1] if name == "l1" else [l1, l2] if name == "l2" else [l1, l2, l3])
        counts = Counter(zip(*[c.tolist() for c in cols]))
        occupancy[name] = {
            "distinct": len(counts),
            "max_usage": max(counts.values()),
            "min_usage": min(counts.values()),
            "codes": len(np.unique(np.stack(cols, 1), axis=0)),
        }

    sha256 = sha(sid_path)
    record = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN,
        "sid": {"path": str(sid_path), "sha256": sha256},
        "stage2_run_id": RUN,
        "sid_path": str(sid_path),
        "sid_sha256": sha256,
        "train_input": str(REPO / "results/stage0_build_parquet_2018/train.parquet"),
        "train_input_sha256": sha(REPO / "results/stage0_build_parquet_2018/train.parquet"),
        "candidate": {
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq",
            "commit": "0f15a6b132d890ce6c62005133274e704be55b4a",
            "config_sha256": sha(REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq/config/train_config.json"),
        },
        "items": int(N),
        "pairs": int(len(pairs)),
        "l1_hard_er": float((c1.sum() ** 2) / (c1 ** 2).sum()),
        "l1_distinct": int(len(np.unique(l1))),
        "distinct_l2_prefixes": int(len(c2)),
        "distinct_trigrams": int(len(c3)),
        "distinct_full": int(len(c4)),
        "l3_collision": float((N - len(c3)) / N),
        "l4_collision": float((N - len(c4)) / N),
        "l1_pos_prefix_hit": pos_hit,
        "l1_neg_prefix_hit": neg_hit,
        "l3_refinement_gain_bits": float(np.log2(prefix_group).mean()),
        "conditional_g3_bits": float(h_cond),
        "entropy_bits": entropy,
        "occupancy": occupancy,
        "checkpoint": str(result / "rqvae_best.pth"),
        "checkpoint_sha256": sha(result / "rqvae_best.pth"),
    }
    out_dir = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sha256}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
