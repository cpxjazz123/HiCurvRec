"""Issue #437: reload the formal Guided checkpoint and recompute the SID."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_guided_rq"
RUN = "stage2_bc22f15a99c84201843ddd69e9bbced1"
RESULT = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
TREE = REPO / "stage2_RQ-VAE" / ARM
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from train_config import load_train_config  # noqa: E402

torch.manual_seed(42)
config = load_train_config(TREE / "config/train_config.json")
tokenizer_config = type("C", (), {
    "hidden_sizes": config.HIDDEN_SIZES, "codebook_dim": config.CODEBOOK_DIM,
    "codebook_num": config.CODEBOOK_NUM, "codebook_size": config.CODEBOOK_SIZE,
    "vq_type": config.VQ_TYPE, "beta": config.BETA, "sk_epsilon": config.SK_EPSILON,
    "sk_iters": config.SK_ITERS, "dropout": 0.0,
    "ema_decay": getattr(config, "EMA_DECAY", 0.99), "fix_code_embs": False})()
model = RQVAE(tokenizer_config, in_dim=768)
ckpt = torch.load(RESULT / "rqvae_best.pth", map_location="cpu")
state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
model.load_state_dict(state)
model.eval()
embeddings = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32")
buckets = torch.from_numpy(np.load(REPO / "results/research/issue354/guided_sid_buckets.npz")["buckets"].astype(np.int64))
with torch.no_grad():
    tokens = model.get_indices(torch.from_numpy(embeddings), first_codes=buckets).numpy()
sids = json.loads((RESULT / "item_sids.json").read_text())
mismatch = 0
l1_mismatch = 0
for item, row in enumerate(tokens.tolist()):
    published = [int(v) for v in sids[str(item)][:3]]
    if published != row[:3]:
        mismatch += 1
    if row[0] != int(buckets[item]):
        l1_mismatch += 1
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
report = {"arm": ARM, "run": RUN,
          "sid_sha256": sha(RESULT / "item_sids.json"),
          "checkpoint_sha256": sha(RESULT / "rqvae_best.pth"),
          "mismatch": mismatch, "l1_bucket_mismatch": l1_mismatch,
          "items": int(len(tokens)),
          "buckets_sha256": sha(REPO / "results/research/issue354/guided_sid_buckets.npz")}
(REPO / "results/research/issue437/verify_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k: report[k] for k in ("sid_sha256", "checkpoint_sha256", "mismatch", "l1_bucket_mismatch")}))
