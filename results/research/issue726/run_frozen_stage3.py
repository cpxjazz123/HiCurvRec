"""Issue #726: run the fixed 9956a50 Stage3 snapshot on one Stage2 SID.

The shared frozen_run helper hardcodes the older 06223995 snapshot.  This
wrapper only changes the materialised commit; it still verifies the frozen
trainer SHA-256 before import and runs the single-card 4096/512 protocol.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
SID = REPO / ("results/stage2_RQ-VAE/_runs/stage2_ad0e12d4c2114e5ca88dc98f63b241d9/"
              "TIGER_2018_hgrec3_rq/result/item_sids.json")
sys.path.insert(0, str(REPO))
import tools.stage3.frozen_run as frozen  # noqa: E402

frozen.FROZEN_COMMIT = "9956a50d6d8dc8f9af4ec979250c6e892f02f33e"
sys.argv = [str(Path(__file__)), "--variant", "TIGER_2018_hgrec3_rq",
            "--sid", str(SID)]
raise SystemExit(frozen.main())
