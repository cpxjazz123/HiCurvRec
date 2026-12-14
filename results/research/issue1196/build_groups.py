"""Build issue #1196 group graphs and stats on the frozen host assets; no training."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from .balanced_forman import build_groups
import graphcoord as GC

def _sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main() -> int:
    root=GC.repo_root(); adj=GC.load_adjacency(); train=root/'results/stage0_build_parquet_2018/train.parquet'
    result=build_groups(adj, train)
    out=root/'results/research/issue1196'
    payload = {}
    for name, matrix in result["matrices"].items():
        payload[f"{name}_data"] = matrix.data
        payload[f"{name}_indices"] = matrix.indices
        payload[f"{name}_indptr"] = matrix.indptr
        payload[f"{name}_shape"] = np.asarray(matrix.shape)
    path=out/'groups.npz'; np.savez(path, **payload)
    stats={"schema":"genrec.issue1196.groups/1","groups_path":"results/research/issue1196/groups.npz","groups_sha256":_sha(path),
           "stats":result["stats"],"matched_backfill_edge_count":result["matched_backfill_edge_count"],
           "backfill_weight_each":result["backfill_weight_each"],"removed_edges":len(result["removed_edges"]),
           "supported_removed_edges":len(result["supported_removed_edges"]),
           "holdout_source":result["holdout_source"],"used_validation":False,"used_test":False}
    (out/'groups.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))
    return 0

if __name__ == '__main__': raise SystemExit(main())
