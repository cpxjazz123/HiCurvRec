"""Issue #1167 offline export check: anchor rows + four-code uniqueness (no training)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq"
sys.path.insert(0, str(TREE))
import v62_export as X
import v62_target as T

PHASE1 = X.PHASE1_SID
V61 = ROOT / "results/stage2_RQ-VAE/_runs/stage2_3a6b5a07bf5543f583b08d8ab3032dce/TIGER_2018_graphrecip_v61_l3diff_rq/result/item_sids.json"
OUT = ROOT / "results/research/issue1167/export_check/item_sids.json"
RESULT = ROOT / "results/research/issue1167/export_check/result.json"


def main() -> None:
    phase1 = X._phase1_full()
    v61 = np.asarray(list(json.loads(V61.read_text()).values()), dtype=np.int64)
    if v61.shape != phase1.shape:
        raise RuntimeError("v61 SID shape mismatch")
    target = T.V62Target()
    raw3 = phase1[:, :3].copy()
    # Tail surrogate: the archived v61 L3 tokens, used only to exercise the
    # export map; no new Stage2/SID run is performed.
    raw3[~target.anchor, 2] = v61[~target.anchor, 2]
    full = X.extend_anchor_collisions(raw3, phase1, target.anchor, [256, 256, 256])
    audit = X.assert_anchor_freeze(full, phase1, target.anchor)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({str(i): [int(v) for v in row] for i, row in enumerate(full)}))
    g1 = X.run_g1_check(OUT)
    payload = {
        "schema": "genrec.issue1167.export_check/1",
        "phase1_sid": str(PHASE1),
        "phase1_sid_sha256": X.PHASE1_SID_SHA,
        "v61_sid": str(V61),
        "v61_sid_sha256": X._sha(V61),
        "target": str(target.path),
        "target_digest": target.digest,
        "anchor_count": int(target.anchor.sum()),
        "anchor_mass": float(target.anchor_mass),
        "tail_count": int((~target.anchor).sum()),
        "tail_moved_count": int(target.tail_moved_count),
        "v61_moved_count": int(target.v61_moved_count),
        "v61_tail_intersection": int(target.v61_tail_intersection),
        "candidate_sid": str(OUT),
        "candidate_sid_sha256": X._sha(OUT),
        "full_unique": int(len(np.unique(full, axis=0))),
        "full_items": int(len(full)),
        "anchor_mismatches": int(audit["anchor_mismatches"]),
        "tail_col1_mismatches": int(audit["tail_col1_mismatches"]),
        "tail_col2_mismatches": int(audit["tail_col2_mismatches"]),
        "g1": g1,
        "training": False,
        "stage2": False,
        "stage3": False,
        "stage4": False,
        "r2": False,
    }
    RESULT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
