import os, sys, pathlib
os.environ['GENREC_SINGLE_GPU']='1'
ROOT=pathlib.Path('/fs04/ar57/wenyu/GeneRec'); TREE=ROOT/'stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq'
sys.path.insert(0,str(TREE))
import train_rqvae as t
out=ROOT/'results/research/issue745/fresh_entry'
out.mkdir(parents=True,exist_ok=True)
t.EPOCHS=1
t.RESULT_DIR=out; t.OUTPUT_SID=out/'sids_for_hgrec.npy'; t.OUTPUT_JSON=out/'item_sids.json'; t.CHECKPOINT=out/'rqvae_best.pth'; t.LOG_DIR=out/'logs'
if hasattr(t,'METRICS_PATH'): t.METRICS_PATH=t.LOG_DIR/'training_metrics.jsonl'
if hasattr(t,'EXPORT_MANIFEST'): t.EXPORT_MANIFEST=t.RESULT_DIR/'export_manifest.json'
t.main()
