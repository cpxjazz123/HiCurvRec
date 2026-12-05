"""Issue #684 / CLAUDE 63: layered metrics for the authorized CoST SID."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_cost3_rq"
RUN = "stage2_effad8aa939e42f587f5484c83f23ecb"
N = 9922
SEED = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    result = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
    sid_path = result / "item_sids.json"
    d = json.loads(sid_path.read_text())
    rows = [d[str(i)] for i in range(len(d))]
    width = len(rows[0])
    sid = np.array(rows, dtype=np.int64)
    cols = [sid[:, i] for i in range(width)]
    l1 = cols[0]
    c1 = np.bincount(l1, minlength=256).astype(np.float64)
    c2 = Counter(zip(*[c.tolist() for c in cols[:2]]))
    c3 = Counter(map(tuple, sid.tolist()))
    prefix_group = np.array([c2[tuple(row[:2])] for row in sid.tolist()], dtype=np.float64)
    joint = Counter(map(tuple, sid.tolist()))
    total = sum(c2.values())
    h_cond = 0.0
    for prefix, n_ab in c2.items():
        within = {v: cnt for v, cnt in joint.items() if tuple(v[:2]) == prefix}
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
    pos_hit = float((l1[pairs[:, 0]] == l1[pairs[:, 1]]).mean())
    negs = np.array([rng.integers(0, N) for _ in range(len(pairs))], dtype=np.int64)
    for i, (a, _t) in enumerate(pairs):
        obs = observed.get(int(a), set())
        for _ in range(100):
            if int(negs[i]) not in obs and int(negs[i]) != int(a):
                break
            negs[i] = rng.integers(0, N)
    neg_hit = float((l1[pairs[:, 0]] == l1[negs]).mean())

    entropy = {}
    for name, arr in (("l1", sid[:, 0]), ("l2", sid[:, 1]), ("l3", sid[:, 2])):
        counts = np.bincount(arr, minlength=256).astype(np.float64)
        p = counts / counts.sum(); p = p[p > 0]
        entropy[name] = float(-(p * np.log2(p)).sum())

    occupancy = {}
    for level in range(width):
        counts = Counter(sid[:, level].tolist())
        occupancy[f"l{level + 1}"] = {"distinct": len(counts),
                                      "max_usage": max(counts.values()),
                                      "min_usage": min(counts.values()),
                                      "codes": len(counts)}
    counts = Counter(map(tuple, sid.tolist()))
    occupancy["full"] = {"distinct": len(counts), "max_usage": max(counts.values()),
                         "min_usage": min(counts.values()), "codes": len(counts)}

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
            "tree": "stage2_RQ-VAE/reproduce/" + ARM,
            "commit": "9a6a261c08ec3cdc7721fd8760c7083a0928c00d",
            "config_sha256": sha(REPO / "stage2_RQ-VAE/reproduce" / ARM / "config/train_config.json"),
        },
        "items": int(N),
        "width": int(width),
        "pairs": int(len(pairs)),
        "l1_hard_er": float((c1.sum() ** 2) / (c1 ** 2).sum()),
        "l1_distinct": int(len(np.unique(sid[:, 0]))),
        "distinct_l2_prefixes": int(len(c2)),
        "distinct_trigrams": int(len(c3)),
        "distinct_full": int(len(Counter(map(tuple, sid.tolist())))),
        "l3_collision": float((N - len(c3)) / N),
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
    print(json.dumps({k: record[k] for k in ("sid_sha256", "width", "l3_collision",
                                             "distinct_trigrams", "l1_distinct",
                                             "distinct_l2_prefixes", "l1_hard_er",
                                             "occupancy")}, indent=1))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
