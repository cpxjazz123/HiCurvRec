"""Issue #960 / CLAUDE.md §63: manual SID layer record for the formal PAT run."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RUN_ID = "stage2_6d2ae99f390744708f238149ef41d471"
ARM = "TIGER_2018_pat_rq"
SID = REPO / ("results/stage2_RQ-VAE/_runs/" + RUN_ID + "/" + ARM +
              "/result/item_sids.json")
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
OUT = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics"
PY2 = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"

sid = SID.resolve()
digest = hashlib.sha256(sid.read_bytes()).hexdigest()
payload = json.loads(sid.read_text())
codes = np.asarray([payload[str(i)][:3] for i in range(len(payload))], dtype=np.int64)
items = codes.shape[0]


def entropy_bits(column: np.ndarray) -> float:
    _, counts = np.unique(column, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def conditional_entropy_bits(child: np.ndarray, parent: np.ndarray) -> float:
    total = len(child)
    value = 0.0
    for key in np.unique(parent):
        mask = parent == key
        value += (mask.sum() / total) * entropy_bits(child[mask])
    return float(value)


h1 = entropy_bits(codes[:, 0])
h2 = entropy_bits(codes[:, 1])
h3 = entropy_bits(codes[:, 2])
h3_given_l2 = conditional_entropy_bits(codes[:, 2], codes[:, 1])
top1 = [float(np.bincount(codes[:, level]).max() / items) for level in range(3)]
triples = len(np.unique(codes, axis=0))
full = len(np.unique(np.asarray([payload[str(i)] for i in range(items)]), axis=0))
quality = json.loads(subprocess.run(
    [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)],
    cwd=str(REPO), capture_output=True, text=True, check=True,
    env={"PYTHONPATH": str(REPO)}).stdout.strip().splitlines()[-1])
record = {
    "schema": "genrec.sid_layers/1",
    "arm": ARM,
    "run_id": RUN_ID,
    "sid": {"path": str(sid), "sha256": digest},
    "stage2_run_id": RUN_ID,
    "sid_path": str(sid),
    "sid_sha256": digest,
    "train_input": str(TRAIN),
    "train_input_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
    "items": items,
    "pairs": int(len(pd.read_parquet(TRAIN))),
    "l1_hard_er": 1.0 - top1[0],
    "l1_distinct": int(np.unique(codes[:, 0]).size),
    "distinct_l2_prefixes": int(len(np.unique(codes[:, :2], axis=0))),
    "distinct_trigrams": int(triples),
    "distinct_full": int(full),
    "l3_collision": float(1.0 - triples / items),
    "l4_collision": float(1.0 - full / items),
    "l1_pos_prefix_hit": None,
    "l1_neg_prefix_hit": None,
    "l3_refinement_gain_bits": float(h3 - h3_given_l2),
    "conditional_g3_bits": h3_given_l2,
    "entropy_bits": {"L1": h1, "L2": h2, "L3": h3},
    "sid_quality": quality,
    "notes": ("issue960 manual record; l1_hard_er=1-top1_share(L1); "
              "conditional_g3_bits=H(L3|L2 prefix) in bits; "
              "l3_refinement_gain_bits=H(L3)-H(L3|L2)=I(L2;L3) in bits; "
              "positive/negative prefix hits need downstream interactions and stay null"),
}
OUT.mkdir(parents=True, exist_ok=True)
target = OUT / (digest + ".json")
target.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({k: record[k] for k in
                  ("sid_sha256", "items", "l1_hard_er", "l1_distinct",
                   "distinct_l2_prefixes", "distinct_trigrams", "l3_collision",
                   "conditional_g3_bits", "l3_refinement_gain_bits")}, indent=1))
print("quality", quality["collision"], quality["quant_error"], quality["effective_rank"])
print("wrote", target.relative_to(REPO))
