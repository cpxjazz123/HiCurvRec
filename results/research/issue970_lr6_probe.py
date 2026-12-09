import os,sys
from pathlib import Path
REPO=Path('.').resolve(); TREE=REPO/'stage2_RQ-VAE/reproduce/TIGER_2018_grisrq_rq'
sys.path.insert(0,str(TREE)); os.environ['GENREC_SINGLE_GPU']='1'; os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import train_rqvae as t
OUT=REPO/'results/research/issue970/lr6_probe'; OUT.mkdir(parents=True,exist_ok=True)
t.RESULT_DIR=OUT; t.OUTPUT_SID=OUT/'sids_for_hgrec.npy'; t.OUTPUT_JSON=OUT/'item_sids.json'
t.CHECKPOINT=OUT/'rqvae_best.pth'; t.LOG_DIR=OUT/'logs'; t.METRICS_PATH=OUT/'training_metrics.jsonl'
t.EPOCHS=100; t.EVAL_INTERVAL=10; t.NUM_WORKERS=0; t.LR=1e-6
t.main()
