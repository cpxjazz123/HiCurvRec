"""Evaluate held-out 32-d coordinate recovery for the three issue #1196 groups."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from .balanced_forman import holdout_transitions
from .evaluate_coordinates import heldout_pair_metrics
import graphcoord as GC

def load_group(path: Path, name: str) -> sparse.csr_matrix:
    with np.load(path, allow_pickle=False) as z:
        data=z[f"{name}_data"]; indices=z[f"{name}_indices"]; indptr=z[f"{name}_indptr"]; shape=tuple(int(v) for v in z[f"{name}_shape"])
    return sparse.csr_matrix((data,indices,indptr),shape=shape)

def main() -> int:
    root=GC.repo_root(); path=root/"results/research/issue1196/groups.npz"
    ids=np.load(root/"assets/behavior_graph_2018/item_ids.npy", allow_pickle=False)
    transitions=holdout_transitions(root/"results/stage0_build_parquet_2018/train.parquet")
    metrics={name: heldout_pair_metrics(load_group(path,name), ids, transitions) for name in ("group1","group2","group3")}
    out=root/"results/research/issue1196/coordinate_metrics.json"
    out.write_text(json.dumps({"holdout_source":"train.parquet","used_validation":False,"used_test":False,"metrics":metrics},indent=2)+'\n')
    print(json.dumps(metrics,indent=2)); return 0

if __name__ == '__main__': raise SystemExit(main())
