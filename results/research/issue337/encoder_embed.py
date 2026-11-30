"""Read-only encoder embeddings for the two archived checkpoints (issue #337)."""
import sys
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(".").resolve()
RUN, OUT = sys.argv[1], Path(sys.argv[2])
src = REPO / "results/stage2_RQ-VAE/_runs" / RUN
arm = [p for p in (src.iterdir()) if p.is_dir()][0]
src_tree = arm / "src"
sys.path.insert(0, str(src_tree))
from model.model import RQVAE  # noqa: E402

ckpt = arm / "result/rqvae_best.pth"
state = torch.load(ckpt, map_location="cpu")
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]
config = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3,
                         codebook_size=(256, 256, 256), codebook_dim=32, dropout=0.0,
                         beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                         sk_epsilon=0.003, sk_iters=50)
embeddings = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy")
model = RQVAE(config, in_dim=embeddings.shape[1])
model.load_state_dict(state)
model.eval()
with torch.no_grad():
    latent = model.encoder(torch.from_numpy(embeddings).float()).cpu().numpy()
np.save(OUT, latent.astype(np.float32))
print("saved", latent.shape, "from", ckpt)
