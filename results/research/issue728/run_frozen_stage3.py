"""Issue #728: run the fixed 9956a50 Stage3 snapshot on the R3 SID.

R3's Stage2 result has no export_manifest.json (the R3 trainer exports only
item_sids.json/rqvae_best.pth), so call the frozen worker directly after
materialising and verifying the snapshot instead of writing a fake manifest.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
SID = REPO / ("results/stage2_RQ-VAE/_runs/stage2_5fc4337d1e034160918565f7581e64ad/"
              "TIGER_2018_r3_rq/result/item_sids.json")
sys.path.insert(0, str(REPO))
import tools.stage3.frozen_run as frozen  # noqa: E402

frozen.FROZEN_COMMIT = "9956a50d6d8dc8f9af4ec979250c6e892f02f33e"
frozen.VARIANT = "TIGER_2018_r3_rq"
frozen.SID = SID
frozen.SNAPSHOT = REPO / "results/research/issue424/runs" / frozen.VARIANT
frozen.SNAPSHOT_STAGE3 = frozen.SNAPSHOT / "stage3_T5Train"
frozen.SNAPSHOT_TRAINER = frozen.SNAPSHOT_STAGE3 / "train_HG-Rec.py"
frozen._materialise()
os.environ["GENREC_SINGLE_GPU"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["WORLD_SIZE"] = "1"
raise SystemExit(frozen._worker())
