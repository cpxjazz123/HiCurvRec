"""Issue #1043: per-motif centred TR-CBT diagnostics (no training)."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402
import geokernel_u3_recip as W  # noqa: E402

identity = W.build_target()
payload = {
    "schema": "genrec.issue1043.trcbt_diag/1",
    "motif": "recip",
    "rule_id": trcbt.RULE_ID,
    "kappa": identity["kappa"],
    "log_s": identity["log_s"],
    "s": identity["s"],
    "trust_region_alpha": identity["trust_region_alpha"],
    "sum_log_s": identity["sum_log_s"],
    "distinct_scales": identity["distinct_scales"],
    "orthogonal_procrustes": identity["orthogonal_procrustes"],
    "raw_delta": identity["raw_delta"],
    "full_procrustes": identity["full_procrustes"],
    "target_sha256": identity["target_sha256"],
    "degenerate": identity["degenerate"],
}
out = ROOT / "results" / "research" / "issue1043" / "trcbt_diag_recip.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=1))
print(out)
