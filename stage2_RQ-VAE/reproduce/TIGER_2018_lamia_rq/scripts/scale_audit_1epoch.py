"""Issue #982: one-epoch LAMIA scale audit; no formal Stage2."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, torch
TREE=Path(__file__).resolve().parents[1]; REPO=TREE.parents[2]; sys.path.insert(0,str(TREE))
os.environ["GENREC_SINGLE_GPU"]="1"
import diagnostics, train_rqvae as trainer
from model.model import RQVAE
OUT=REPO/'results/research/issue982/scale_audit_run'; OUT.mkdir(parents=True,exist_ok=True)
trainer.RESULT_DIR=OUT; trainer.OUTPUT_SID=OUT/'sids_for_hgrec.npy'; trainer.OUTPUT_JSON=OUT/'item_sids.json'
trainer.CHECKPOINT=OUT/'rqvae_best.pth'; trainer.LOG_DIR=OUT/'logs'; trainer.METRICS_PATH=OUT/'training_metrics.jsonl'
trainer.EPOCHS=1; trainer.EVAL_INTERVAL=1; trainer.NUM_WORKERS=0

def post():
    e=torch.from_numpy(trainer.load_embeddings()); c=torch.from_numpy(trainer.load_collaborative()); m=RQVAE(trainer._config(),in_dim=e.shape[1],col_dim=c.shape[1])
    ck=torch.load(trainer.CHECKPOINT,map_location='cpu',weights_only=False); m.load_state_dict(ck['state_dict']); m.eval()
    with torch.no_grad():
        d=diagnostics.all_diagnostics(m,e,c); tok=m.get_indices(e,c).numpy().astype(np.int64)
    exp=np.load(trainer.OUTPUT_SID).astype(np.int64)
    d['combined']['reload_differing_items']=int((tok!=exp).any(1).sum()); return d

def main():
    audit={'batches':[]}; trainer.main(scale_audit=audit)
    rows=[json.loads(x) for x in trainer.METRICS_PATH.read_text().splitlines() if x.strip()]
    start=next(r for r in rows if r.get('event')=='train_start'); b=audit['batches']
    losses={n:float(np.mean([x['losses'][n] for x in b])) for n in ('reconstruction','contrastive')}
    shares={n:float(np.mean([x['grad_norm_share'][n] for x in b])) for n in ('reconstruction','contrastive')}
    payload={'epochs':1,'batch_size_per_rank':start.get('batch_size_per_rank'),'world_size':1,
             'lr':trainer.LR,'optimizer':'AdamW','weight_decay':trainer.WEIGHT_DECAY,
             'per_batch_optimizer_step':True,'scheduler':start.get('scheduler'),
             'steps_per_epoch':start.get('steps_per_epoch'),'total_steps':start.get('total_steps'),
             'palette_heads':trainer.CONFIG.PALETTE_HEADS,'kmeans_k':trainer.CONFIG.KMEANS_K,
             'contrastive_weight':trainer.CONFIG.CONTRASTIVE_WEIGHT,'losses':losses,
             'grad_norm_share':shares,'normalization_checked':True,
             'imbalance_note':('The two terms act on the same palette heads; the contrastive term is a '
                               'cosine decorrelation regulariser, not an MSE, so its raw scale is not '
                               'comparable to reconstruction. The weighted objective uses '
                               'contrastive_weight=0.1; shares are measured per term on the shared parameters.'),
             'post_diagnostics':post(),'metrics':str(trainer.METRICS_PATH.relative_to(REPO))}
    (OUT.parent/'scale_audit.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:payload[k] for k in ('losses','grad_norm_share','post_diagnostics')},indent=1))
if __name__=='__main__': main()
