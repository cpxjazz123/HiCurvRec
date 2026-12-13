"""Issue #1146: inference-only beam-20 candidate export with the frozen checkpoint."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path('/fs04/ar57/wenyu/GeneRec')
STAGE3 = ROOT / 'stage3_T5Train'
OUT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / 'results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/ckpt/Amazon_2018_Instruments/Dec-10-2026_05-53-27/HG_Rec_best.pth'
SID = ROOT / 'results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json'

os.environ.setdefault('GENREC_SINGLE_GPU', '1')
os.environ.setdefault('GENREC_DETERMINISTIC', '1')
os.environ.setdefault('GENREC_CAPTURE_TOP20', '1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ.setdefault('PYTHONHASHSEED', '42')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(STAGE3))

spec = importlib.util.spec_from_file_location('stage3_trainer', STAGE3 / 'train_HG-Rec.py')
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

trainer.NUM_EPOCHS = 0
trainer.TEST_ONLY_CKPT = str(CHECKPOINT)
trainer.CAPTURE_TOP20 = True
trainer.COUNT_ONLY = False
trainer.SID_PREDICTION_DUMP = False
trainer.RECORD_DECODE_TRACE = False
trainer.PER_USER_DUMP = False
trainer.NO_EVAL = True
trainer.SKIP_TEST = False
trainer.BF16 = True
trainer.FAST = False
trainer.COMPILE = False
trainer.USE_LR_SCHEDULER = False
trainer.DATASET_PATH = str(ROOT / 'results/stage0_build_parquet_2018') + '/'
trainer.CODE_PATH = str(SID)
trainer.RESULTS_DIR = str(ROOT / 'results')
trainer.STAGE2_RESULTS = str(ROOT / 'results/stage2_RQ-VAE')
trainer.STAGE3_RESULTS = str(ROOT / 'results/stage3_T5Train')
trainer.RQVAE_VARIANT = 'TIGER_2018_graphrecip_k64_base_rq'
trainer.LOG_PATH = str(OUT / 'export/logs')
trainer.SAVE_PATH = str(OUT / 'export/ckpt')

if __name__ == '__main__':
    trainer.main()
