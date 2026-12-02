"""Issue #450: reload the DRQ continuous VAE + fixed centroids and replay the SID."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_drqv2_rq"
RESULT = REPO / "results/stage2_RQ-VAE" / ARM
TREE = REPO / "stage2_RQ-VAE" / ARM
EMBEDDINGS = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
sys.path.insert(0, str(TREE))
from train_drq import ContinuousVAE  # noqa: E402
from quantize import quantize_mu, collision as collision_of  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
provenance = json.loads((RESULT / "endpoint_provenance.json").read_text())
if provenance.get("status") != "verified":
    raise SystemExit("endpoint provenance is not verified: " + str(provenance.get("status")))
if provenance.get("checkpoint_sha256") != sha(RESULT / "continuous_vae.pth"):
    raise SystemExit("checkpoint hash differs from the provenance sidecar")
if provenance.get("last_logged_epoch") != 1000 or provenance.get("epochs_configured") != 1000:
    raise SystemExit("endpoint epoch evidence does not show 1000")
if provenance.get("seed") != 42:
    raise SystemExit("seed evidence is not 42")
state = torch.load(RESULT / "continuous_vae.pth", map_location="cpu")
model = ContinuousVAE()
model.load_state_dict(state)
model.eval()
embeddings = np.load(EMBEDDINGS).astype("float32")
with torch.no_grad():
    mu = model.encode_mu(torch.from_numpy(embeddings)).numpy()
saved = np.load(RESULT / "centroids.npz")
centroids = [saved[f"arr_{level}"] for level in range(3)]
extended, _ = quantize_mu(mu, centroids)
published = json.loads((RESULT / "item_sids.json").read_text())
mismatch = 0
for item, row in enumerate(extended.tolist()):
    if [int(v) for v in published[str(item)]] != row:
        mismatch += 1
report = {
    "arm": ARM,
    "run": "results/stage2_RQ-VAE/TIGER_2018_drqv2_rq",
    "checkpoint_epoch": provenance["last_logged_epoch"],
    "checkpoint_selection": "final_epoch" if provenance["status"] == "verified" else "unknown",
    "endpoint_provenance": str(RESULT / "endpoint_provenance.json"),
    "endpoint_provenance_sha256": sha(RESULT / "endpoint_provenance.json"),
    "checkpoint_sha256": sha(RESULT / "continuous_vae.pth"),
    "centroids_sha256": sha(RESULT / "centroids.npz"),
    "function": "stage2_RQ-VAE/TIGER_2018_drqv2_rq/quantize.py::quantize_mu",
    "function_sha256": sha(TREE / "quantize.py"),
    "sid_sha256": sha(RESULT / "item_sids.json"),
    "sid_mismatch": mismatch,
    "collision": collision_of(extended),
    "items": int(len(extended)),
}
(REPO / "results/research/issue450/reload_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k: report[k] for k in ("sid_sha256", "sid_mismatch", "collision",
                                          "checkpoint_epoch", "checkpoint_selection")}))
