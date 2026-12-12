from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v43_mixedselect_rq"
OUT = ROOT / "results/research/issue1109/calibration"
sys.path.insert(0, str(TREE))

import curvdiff_mixed as CV  # noqa: E402
import graphrecip as GREC  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    graph_path = ROOT.joinpath(*GREC.FORWARD_REL)
    items_path = ROOT.joinpath(*GREC.GC.ITEMS_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    graph = GREC.load_forward(graph_path)
    ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    t0 = time.time()
    payload = CV.build_arrays(graph, ids, seed=CV.SEED, steps=CV.STEPS,
                              pairs=CV.PAIRS, anchor=CV.ANCHOR, device="cuda:0")
    audit = payload.pop("audit")
    target = OUT / "motif_recip_mixed_coords.npz"
    CV.GC.save_arrays(target, payload)
    digest = str(payload["content_digest"])
    curvatures = np.asarray(payload["curvatures"]).tolist()
    scales = np.asarray(payload["block_scales"]).tolist()
    a = audit["audits"]
    svd = a["svd32"]["raw"]
    adaptive = a["adaptive"]["raw"]
    gain = {
        "log_distortion_svd32": float(svd["log_distortion"]),
        "log_distortion_adaptive": float(adaptive["log_distortion"]),
        "log_gain": float(svd["log_distortion"] - adaptive["log_distortion"]),
        "relative_error_svd32": float(svd["relative_error_mean"]),
        "relative_error_adaptive": float(adaptive["relative_error_mean"]),
        "relative_gain": float(svd["relative_error_mean"] - adaptive["relative_error_mean"]),
        "spearman_svd32": float(svd["spearman"]),
        "spearman_adaptive": float(adaptive["spearman"]),
    }
    stats = {
        "schema": "genrec.issue1109.step0_calibration/1",
        "arm": "TIGER_2018_graphrecip_v43_mixedselect_rq",
        "rank": CV.RANK,
        "seed": CV.SEED,
        "steps": CV.STEPS,
        "pairs": CV.PAIRS,
        "negative_blocks": CV.NEGATIVE_BLOCKS,
        "positive_blocks": CV.POSITIVE_BLOCKS,
        "curvatures": curvatures,
        "block_scales": scales,
        "alpha": np.asarray(payload["alpha"]).tolist(),
        "log_gamma": float(payload["log_gamma"]),
        "valid_nodes": int(np.asarray(payload["valid"]).sum()),
        "coverage": float(np.asarray(payload["valid"]).mean()),
        "target_path": str(target.relative_to(ROOT)),
        "target_sha256": sha(target),
        "content_digest": digest,
        "heldout_svd32_gain": gain,
        "audit": audit,
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GREC.FORWARD_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": GREC.ITEMS_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GREC.TRAIN_SHA256},
        },
        "seconds": float(time.time() - t0),
        "command": "python3.9 results/research/issue1109/calibrate_step0.py",
    }
    (OUT / "mixed_curvdiff_stats.json").write_text(json.dumps(clean(stats), indent=2) + "\n")
    identity = {
        "schema": "genrec.issue1109.step0_identity/1",
        "target_path": str(target),
        "target_sha256": stats["target_sha256"],
        "target_digest": digest,
        "seed": CV.SEED,
        "rank": CV.RANK,
        "second_order": CV.SECOND_ORDER,
        "curvatures": curvatures,
        "block_scales": scales,
        "valid": stats["valid_nodes"],
        "source": "issue729 curvdiff_mixed; single GPU; 3000 steps",
    }
    (OUT / "target_identity.json").write_text(json.dumps(clean(identity), indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ("curvatures", "block_scales", "valid_nodes", "target_sha256", "content_digest", "heldout_svd32_gain", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
