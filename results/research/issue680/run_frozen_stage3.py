"""Issue #680: run the frozen Stage3 trainer snapshot on the reused LETTER SID."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_letter5_rq"
TREE = REPO / "_issue680_frozen_stage3"
SID = (REPO / "results/stage2_RQ-VAE/_runs/stage2_7aec1b0671b94031ae361625af25422d"
       / ARM / "result/item_sids.json")

sys.path.insert(0, str(TREE))
os.chdir(TREE)
spec = importlib.util.spec_from_file_location("frozen_hgrec", TREE / "train_HG-Rec.py")
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
trainer.CODE_PATH = str(SID)
trainer.RQVAE_VARIANT = ARM
trainer.LOG_PATH = str(REPO / "results/stage3_T5Train" / ARM / "logs") + os.sep
trainer.SAVE_PATH = str(REPO / "results/stage3_T5Train" / ARM / "ckpt") + os.sep
trainer.main()
