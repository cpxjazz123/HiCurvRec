from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
ISSUE = ROOT / "results/research/issue729"
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_rq"
sys.path.insert(0, str(TREE))
import graphrecip as GREC
import curvdiff_mixed as CV

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value

def main():
    graph_path = ROOT.joinpath(*GREC.FORWARD_REL)
    items_path = ROOT.joinpath(*GREC.GC.ITEMS_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    graph = GREC.load_forward(graph_path)
    ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    t0 = time.time()
    payload = CV.build_arrays(graph, ids, seed=CV.SEED, steps=CV.STEPS,
                              pairs=CV.PAIRS, anchor=CV.ANCHOR, device="cuda:0")
    audit = payload.pop("audit")
    target = ISSUE / "motif_recip_mixed_coords.npz"
    CV.GC.save_arrays(target, payload)
    stats = {
        "schema": "genrec.issue729.mixed_recip_curvdiff/1",
        "rank": CV.RANK, "seed": CV.SEED, "second_order": CV.SECOND_ORDER,
        "negative_blocks": CV.NEGATIVE_BLOCKS, "positive_blocks": CV.POSITIVE_BLOCKS,
        "curvatures": np.asarray(payload["curvatures"]).tolist(),
        "alpha": np.asarray(payload["alpha"]).tolist(),
        "block_scales": np.asarray(payload["block_scales"]).tolist(),
        "log_gamma": float(payload["log_gamma"]),
        "valid_nodes": int(np.asarray(payload["valid"]).sum()),
        "coverage": float(np.asarray(payload["valid"]).mean()),
        "target_path": str(target.relative_to(ROOT)),
        "target_sha256": sha(target), "content_digest": str(payload["content_digest"]),
        "audit": audit,
        "inputs": {
            "graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": GREC.FORWARD_SHA256},
            "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": GREC.ITEMS_SHA256},
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GREC.TRAIN_SHA256},
        },
        "seconds": float(time.time() - t0),
        "command": "python3.9 results/research/issue729/calibrate.py",
    }
    (ISSUE / "mixed_curvdiff_stats.json").write_text(json.dumps(clean(stats), indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ("curvatures", "block_scales", "valid_nodes", "target_sha256", "seconds")}, indent=2))

if __name__ == "__main__":
    main()
