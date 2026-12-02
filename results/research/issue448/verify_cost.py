"""Issue #448: reload the formal CoST checkpoint and recompute the SID."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_cost2_rq"
RUN = "stage2_435ec3f52c0745a981687d4d64c64869"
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
ckpt = torch.load(RESULT / "rqvae_best.pth", map_location="cpu", weights_only=False)
state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
model.load_state_dict(state)
model.eval()
embeddings = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32")
with torch.no_grad():
    tokens = model.get_indices(torch.from_numpy(embeddings)).numpy()
sids = json.loads((RESULT / "item_sids.json").read_text())
mismatch = 0
for item, row in enumerate(tokens.tolist()):
    if [int(v) for v in sids[str(item)][:3]] != row[:3]:
        mismatch += 1
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
report = {"arm": ARM, "run": RUN,
          "sid_sha256": sha(RESULT / "item_sids.json"),
          "checkpoint_sha256": sha(RESULT / "rqvae_best.pth"),
          "checkpoint_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
          "checkpoint_selection": ckpt.get("selection") if isinstance(ckpt, dict) else None,
          "mismatch": mismatch, "items": int(len(tokens)),
          "cost_py_sha256": sha(f"stage2_RQ-VAE/{ARM}/losses/cost.py"),
          "trainer_sha256": sha(f"stage2_RQ-VAE/{ARM}/train_rqvae.py")}
(REPO / "results/research/issue448/verify_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k: report[k] for k in ("sid_sha256", "checkpoint_sha256", "checkpoint_epoch",
                                          "checkpoint_selection", "mismatch")}))
