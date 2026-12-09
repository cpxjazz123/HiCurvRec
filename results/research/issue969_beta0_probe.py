import os, sys
from pathlib import Path
import torch
REPO=Path('.').resolve(); TREE=REPO/'stage2_RQ-VAE/reproduce/TIGER_2018_grisrq_rq'
sys.path.insert(0,str(TREE)); os.environ['GENREC_SINGLE_GPU']='1'
import train_rqvae as t
OUT=REPO/'results/research/issue969/beta0_probe'; OUT.mkdir(parents=True,exist_ok=True)
t.RESULT_DIR=OUT; t.OUTPUT_SID=OUT/'sids_for_hgrec.npy'; t.OUTPUT_JSON=OUT/'item_sids.json'
t.CHECKPOINT=OUT/'rqvae_best.pth'; t.LOG_DIR=OUT/'logs'; t.METRICS_PATH=OUT/'training_metrics.jsonl'
t.EPOCHS=50; t.EVAL_INTERVAL=5; t.NUM_WORKERS=0; t.GRAPH_BETA=0.0
t.main()
