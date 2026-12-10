"""Issue #1042: per-motif TR-CBT target diagnostics (no training)."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402
import geokernel_u3_wedge as W  # noqa: E402

identity = W.build_target()
frozen = W.load_frozen()
with np.load(identity["target_path"], allow_pickle=False) as data:
    coords = data["coords"].astype(np.float64)
base = frozen["coords"].astype(np.float64)
delta = float(np.linalg.norm(coords - base) / np.linalg.norm(base))
payload = {
    "schema": "genrec.issue1042.trcbt_diag/1",
    "motif": "wedge",
    "rule_id": trcbt.RULE_ID,
    "kappa": identity["kappa"],
    "log_s": identity["log_s"],
    "s": identity["s"],
    "procrustes_vs_frozen": identity["procrustes_vs_frozen"],
    "coords_relative_delta": delta,
    "target_sha256": identity["target_sha256"],
    "degenerate": identity["degenerate"],
    "finite": bool(np.isfinite(coords).all()),
    "scales_bounded": bool(np.all(np.abs(identity["log_s"]) <= trcbt.L_MAX + 1e-12)),
}
out = ROOT / "results" / "research" / "issue1042" / "trcbt_diag_wedge.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=1))
print(out)
