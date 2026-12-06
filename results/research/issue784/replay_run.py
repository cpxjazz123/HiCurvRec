"""Issue #784: reuse tools/iteration/replay.py to recompute the headline from raw artefacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.iteration import replay as R  # noqa: E402

ARM = "TIGER_2018_graphwedge_geokernel_v10_rq"
LOGS = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
gens = sorted((p for p in LOGS.iterdir() if (p / "test_final.json").is_file()),
              key=lambda p: p.stat().st_mtime)
if not gens:
    raise SystemExit("no completed generation")
out = R.write(gens[-1], ROOT / "results/research/issue784/replay")
print(json.dumps({"run": out["run"], "status": out["status"],
                  "checks": [{k: c.get(k) for k in ("check", "expected", "actual", "status")}
                             for c in out["checks"]],
                  "n_eval": out["analysis"].get("metrics", {}).get("n_eval")}, indent=1))
