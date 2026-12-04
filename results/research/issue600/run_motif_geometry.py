"""Issue #600: offline RQ2 geometry for GraphFFL and GraphRecip."""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
ISSUE = ROOT / "results/research/issue600"
sys.path.insert(0, str(ISSUE))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value

def run(name):
    if name == "ffl":
        sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq"))
        import graphffl as GM
        import curvdiff_ffl as CV
        graph_rel, graph_sha = GM.FORWARD_REL, GM.FORWARD_SHA256
        device = "cuda:0"
    else:
        sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"))
        import graphrecip as GM
        import curvdiff_recip as CV
        graph_rel, graph_sha = GM.FORWARD_REL, GM.FORWARD_SHA256
        device = "cuda:1"
    graph_path = ROOT.joinpath(*graph_rel)
    items_path = ROOT.joinpath(*GM.GC.ITEMS_REL)
    metadata_path = ROOT.joinpath(*GM.GC.METADATA_REL)
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    graph = GM.load_forward(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    GM.GC.verify_input(items_path, GM.ITEMS_SHA256, "item ids")
    GM.GC.verify_input(metadata_path, GM.METADATA_SHA256, "metadata")
    GM.GC.verify_input(train_path, GM.TRAIN_SHA256, "train")
    t0 = time.time()
    payload = CV.build_arrays(graph, item_ids, seed=CV.SEED, steps=CV.STEPS,
                              pairs=CV.PAIRS, anchor=CV.ANCHOR, device=device)
    audit = payload.pop("audit")
    target_path = ISSUE / f"motif_{name}_curvdiff_coords.npz"
    CV.GC.save_arrays(target_path, payload)
    stats = {
        "schema": "genrec.issue600.rq2_geometry/1", "motif": name,
        "rank": CV.RANK, "seed": CV.SEED, "second_order": CV.SECOND_ORDER,
        "valid_nodes": int(np.asarray(payload["valid"]).sum()),
        "masked_nodes": int(len(payload["valid"]) - np.asarray(payload["valid"]).sum()),
        "coverage": float(np.asarray(payload["valid"]).mean()),
        "target_path": str(target_path.relative_to(ROOT)), "target_sha256": sha(target_path),
        "content_digest": str(payload["content_digest"]),
        "curvatures": np.asarray(payload["curvatures"]).tolist(),
        "alpha": np.asarray(payload["alpha"]).tolist(),
        "log_gamma": float(payload["log_gamma"]),
        "block_scales": np.asarray(payload["block_scales"]).tolist(),
        "mu": np.asarray(payload["mu"]).tolist(), "sd_scalar": float(np.asarray(payload["sd"])[0]),
        "audit": audit,
        "inputs": {"graph": {"path": str(graph_path.relative_to(ROOT)), "sha256": graph_sha},
                   "item_ids": {"path": str(items_path.relative_to(ROOT)), "sha256": GM.ITEMS_SHA256},
                   "metadata": {"path": str(metadata_path.relative_to(ROOT)), "sha256": GM.METADATA_SHA256},
                   "train": {"path": str(train_path.relative_to(ROOT)), "sha256": GM.TRAIN_SHA256}},
        "seconds": float(time.time() - t0),
        "command": f"python3.9 results/research/issue600/run_motif_geometry.py {name}",
    }
    (ISSUE / f"curvdiff_stats_{name}.json").write_text(json.dumps(clean(stats), indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ("motif", "coverage", "curvatures", "seconds")}, indent=2))

if __name__ == "__main__":
    run(sys.argv[1])
