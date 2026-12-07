"""Issue #801: collect MME-SID Stage2 metrics and checkpoint reload identity."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_mmesid_rq"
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
    run_dir = result.parents[1]
    run_id = run_dir.name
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
    t.set_seed(t.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(t._tokenizer_config(), in_dim=embeddings.shape[1], collab_dim=64).to(device)
    payload = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    with torch.no_grad():
        reloaded = model.get_indices(torch.from_numpy(embeddings).to(device),
                                     infer_use_sk=False).cpu().numpy()
    differing = int((reloaded != raw).any(axis=1).sum())
    item_sids = json.loads(json_path.read_text())
    report = {
        "schema": "genrec.sid_layers/1",
        "arm": "TIGER_2018_mmesid_rq",
        "run_id": run_id,
        "sid": {"path": str(json_path), "sha256": sha(json_path)},
        "stage2_run_id": run_id,
        "sid_path": str(json_path),
        "sid_sha256": sha(json_path),
        "sid_npy": str(sid_path),
        "sid_npy_sha256": sha(sid_path),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha(ckpt_path),
        "rows": int(sid.shape[0]),
        "raw_unique": int(len(codes)),
        "collision": float(1.0 - len(codes) / len(raw)),
        "l3_collision": float(1.0 - len(codes) / len(raw)),
        "extended_unique": int(len(np.unique(sid, axis=0))),
        "levels": levels,
        "reload_differing_items": differing,
        "reload_equal": differing == 0,
        "item_sids_entries": len(item_sids),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_selection": payload.get("selection"),
        "graph_target": None,
        "read_stage3_scores": False,
        "notes": "issue801 MME-SID formal Stage2; metrics keyed by checkpoint-exported item_sids.json",
    }
    top = REPO / "results/stage2_RQ-VAE/TIGER_2018_mmesid_rq/stage2_metrics"
    top.mkdir(parents=True, exist_ok=True)
    metrics_path = top / (report["sid_sha256"] + ".json")
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out = Path(__file__).resolve().parent / "STAGE2.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
