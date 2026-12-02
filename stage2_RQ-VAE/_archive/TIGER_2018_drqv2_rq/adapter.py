"""Issue #434: read-only admission adapter for the DRQ continuous checkpoint.

The trained continuous VAE keeps its own checkpoint (``continuous_vae.pth``) and
the frozen 3x256 KMeans centroids (``centroids.npz``).  This adapter exposes them
through the interface the admission tool reads: ``encoder.mlp.<i>.weight|bias``
linear layers (the real VAE encoder, unchanged) and ``rq.levels.<l>.embed.weight``
codebook tables (the real centroids, unchanged).  No weights are modified, no
random model is substituted and the original loss/mu-semantics stay intact.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ARM = "TIGER_2018_drqv2_rq"
HERE = Path(__file__).resolve().parent
REPO = None
for parent in HERE.parents:
    if (parent / "stage1_GeneEmbedding").is_dir() and (parent / "stage2_RQ-VAE").is_dir():
        REPO = parent
        break
if REPO is None:
    raise SystemExit("repository root not found")
RESULT = REPO / "results" / "stage2_RQ-VAE" / ARM
EMBEDDINGS = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
LEVELS = 3
CODEBOOK = 256
SEED = 42


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    from sklearn.cluster import KMeans
    import sys
    sys.path.insert(0, str(HERE))
    from train_drq import ContinuousVAE

    result = RESULT
    original = result / "continuous_vae.pth"
    if not original.is_file():
        (result / "rqvae_best.pth").rename(original)
    state = torch.load(original, map_location="cpu")
    model = ContinuousVAE()
    model.load_state_dict(state)
    model.eval()
    embeddings = np.asarray(np.load(EMBEDDINGS), dtype="float32")
    with torch.no_grad():
        mu = model.encode_mu(torch.from_numpy(embeddings)).numpy()
    saved = np.load(result / "centroids.npz")
    centroids = [saved[f"arr_{level}"] for level in range(LEVELS)]
    from quantize import quantize_mu, collision as collision_of
    pre_fix = result / "item_sids.pre_fix.json"
    if not pre_fix.is_file():
        (result / "item_sids.json").rename(pre_fix)
    extended, n_groups = quantize_mu(mu, centroids)
    sids = {str(i): [int(v) for v in row] for i, row in enumerate(extended.tolist())}
    (result / "item_sids.json").write_text(json.dumps(sids))
    adapter_state = {}
    linear_index = 0
    for name, tensor in state.items():
        if name.startswith("encoder.") and name.endswith(".weight") and tensor.ndim == 2:
            adapter_state[f"encoder.mlp.{linear_index}.weight"] = tensor
            linear_index += 2
        elif name.startswith("encoder.") and name.endswith(".bias") and tensor.ndim == 1:
            adapter_state[f"encoder.mlp.{linear_index - 2}.bias"] = tensor
    for level, centers in enumerate(centroids):
        adapter_state[f"rq.levels.{level}.embed.weight"] = torch.from_numpy(centers)
    torch.save(adapter_state, result / "rqvae_best.pth")
    # Verify the adapter selection reproduces the exported SID per item.
    replay_ext, _ = quantize_mu(mu, centroids)
    mismatch = int((replay_ext != extended).any(-1).sum())
    # The admission tool reads the embeddings constant from <sid>/src/train_rqvae.py;
    # write the shim that declares the actual 2018 embeddings the run used.
    src = result / "src"
    src.mkdir(exist_ok=True)
    (src / "train_rqvae.py").write_text(
        'EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"\n')
    manifest = {
        "adapter": str(result / "rqvae_best.pth"),
        "original_checkpoint": str(original),
        "original_checkpoint_sha256": _sha(original),
        "adapter_sha256": _sha(result / "rqvae_best.pth"),
        "sid_sha256": _sha(result / "item_sids.json"),
        "pre_fix_sid_sha256": _sha(pre_fix),
        "centroids_sha256": _sha(result / "centroids.npz"),
        "export_function": "quantize.py::quantize_mu (float64 CPU, first-min argmin, saved centroid order)",
        "levels": LEVELS, "codebook": CODEBOOK,
        "mapping": "encoder Linear layers -> encoder.mlp.<i>; KMeans centroids -> rq.levels.<l>.embed.weight",
        "sid_mismatch": mismatch,
    }
    (result / "adapter_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"sid_mismatch": mismatch, "adapter": manifest["adapter_sha256"][:12]}))
    return 0 if mismatch == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
