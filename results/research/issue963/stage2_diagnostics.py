"""Issue #963: codebook diagnostics + manual layer record for the CARD official SID."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
SNAP = REPO / ("results/stage2_RQ-VAE/_runs/"
               "stage2_db3d2e910f02422bb0d41fea8a84ae9c/TIGER_2018_card_rq")
RUN = SNAP / "result"
sys.path.insert(0, str(SNAP / "src"))
import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

RUN_ID = "stage2_db3d2e910f02422bb0d41fea8a84ae9c"
ARM = "TIGER_2018_card_rq"
SID = (RUN / "item_sids.json").resolve()
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
PY2 = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
features = torch.from_numpy(embeddings)
model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
checkpoint = torch.load(RUN / "rqvae_best.pth", map_location=device)
model.load_state_dict(checkpoint["state_dict"])
model.eval()
with torch.no_grad():
    live = diagnostics.codebook_diagnostics(model, features)
    tokens = model.get_indices(features.to(device), infer_use_sk=False).cpu().numpy().astype(np.int64)

digest = hashlib.sha256(SID.read_bytes()).hexdigest()
payload = json.loads(SID.read_text())
codes = np.asarray([payload[str(i)][:3] for i in range(len(payload))], dtype=np.int64)


def entropy_bits(column):
    _, counts = np.unique(column, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def conditional_bits(child, parent):
    total = len(child)
    return float(sum((parent == key).sum() / total * entropy_bits(child[parent == key])
                     for key in np.unique(parent)))


h1, h2, h3 = (entropy_bits(codes[:, i]) for i in range(3))
h3_l2 = conditional_bits(codes[:, 2], codes[:, 1])
top1 = [float(np.bincount(codes[:, level]).max() / len(codes)) for level in range(3)]
triples = len(np.unique(codes, axis=0))
quality = json.loads(subprocess.run(
    [PY2, "-m", "tools.research.stage2.sid_quality", str(SID)],
    cwd=str(REPO), capture_output=True, text=True, check=True,
    env={"PYTHONPATH": str(REPO)}).stdout.strip().splitlines()[-1])
record = {
    "schema": "genrec.sid_layers/1",
    "arm": ARM,
    "run_id": RUN_ID,
    "sid": {"path": str(SID), "sha256": digest},
    "stage2_run_id": RUN_ID,
    "sid_path": str(SID),
    "sid_sha256": digest,
    "train_input": str(TRAIN),
    "train_input_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
    "items": len(codes),
    "pairs": int(len(pd.read_parquet(TRAIN))),
    "l1_hard_er": 1.0 - top1[0],
    "l1_distinct": int(np.unique(codes[:, 0]).size),
    "distinct_l2_prefixes": int(len(np.unique(codes[:, :2], axis=0))),
    "distinct_trigrams": int(triples),
    "distinct_full": int(len(np.unique(np.asarray([payload[str(i)] for i in range(len(codes))]), axis=0))),
    "l3_collision": float(1.0 - triples / len(codes)),
    "l4_collision": 0.0,
    "l1_pos_prefix_hit": None,
    "l1_neg_prefix_hit": None,
    "l3_refinement_gain_bits": float(h3 - h3_l2),
    "conditional_g3_bits": h3_l2,
    "entropy_bits": {"L1": h1, "L2": h2, "L3": h3},
    "sid_quality": quality,
    "codebook_diagnostics": live,
    "notes": ("issue963 manual record; official checkpoint-exported SID; "
              "conditional_g3_bits=H(L3|L2), refinement=H(L3)-H(L3|L2); "
              "positive/negative prefix hits stay null"),
}
OUT = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / (digest + ".json")).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
summary = {
    "sid_sha256": digest, "items": len(codes),
    "l3_collision": record["l3_collision"],
    "l1_distinct": record["l1_distinct"],
    "sid_quality": {k: quality[k] for k in ("collision", "quant_error", "effective_rank")},
    "codebook": {"active_codes": live["active_codes"], "K_eff": live["K_eff"],
                 "perplexity": live["perplexity"], "collision": live["collision"]},
}
(REPO / "results/research/issue963/stage2_diagnostics.json").write_text(
    json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=1))
