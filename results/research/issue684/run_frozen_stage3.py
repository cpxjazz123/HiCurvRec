"""Issue #684: frozen Stage3 snapshot on the authorized CoST three-code SID."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_cost3_rq"
TREE = REPO / "_issue684_frozen_stage3"
SID = (REPO / "results/stage2_RQ-VAE/_runs/stage2_effad8aa939e42f587f5484c83f23ecb"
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
