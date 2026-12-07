"""Issue #793: record the formal AdaSID Stage2 artifacts and reload identity.

Usage: python collect_stage2.py <result_dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_adasid_rq"
sys.path.insert(0, str(TREE))
import train_rqvae as t  # noqa: E402
from model import RQVAE  # noqa: E402


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    result = Path(sys.argv[1]).resolve()
    sid_path = result / "sids_for_hgrec.npy"
    ckpt_path = result / "rqvae_best.pth"
    json_path = result / "item_sids.json"
    sid = np.load(sid_path).astype(np.int64)
    raw = sid[:, :3]
    codes, counts = np.unique(raw, axis=0, return_counts=True)
    levels = []
    for level in range(3):
        used = np.bincount(raw[:, level], minlength=256)
        levels.append({
            "level": level + 1,
            "used_codes": int((used > 0).sum()),
            "max_share": float(used.max() / used.sum()),
            "entropy_bits": float(-(used[used > 0] / used.sum() *
                                    np.log2(used[used > 0] / used.sum())).sum()),
        })
    embeddings = t.maybe_apply_pca(t.load_embeddings(t.EMBEDDING_FILE), t.PCA_DIM, t.SEED)
    # The trainer sets float32 matmul precision to "high" (TF32).  Reloading
    # under the default "highest" flips 31 near-tie codes; use the trainer's
    # own precision so the reload check exercises the same arithmetic.
    t.set_seed(t.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(t._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    payload = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    with torch.no_grad():
        reloaded = model.get_indices(torch.from_numpy(embeddings).to(device),
                                     infer_use_sk=False).cpu().numpy()
    differing = int((reloaded != raw).any(axis=1).sum())
    item_sids = json.loads(json_path.read_text())
    report = {
        "run_dir": str(result),
        "item_sids": str(json_path),
        "item_sids_sha256": sha(json_path),
        "sid_npy": str(sid_path),
        "sid_npy_sha256": sha(sid_path),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha(ckpt_path),
        "rows": int(sid.shape[0]),
        "raw_unique": int(len(codes)),
        "collision": float(1.0 - len(codes) / len(raw)),
        "extended_unique": int(len(np.unique(sid, axis=0))),
        "levels": levels,
        "reload_differing_items": differing,
        "reload_equal": differing == 0,
        "item_sids_entries": len(item_sids),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_selection": payload.get("selection"),
    }
    out = Path(__file__).resolve().parent / "STAGE2.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
