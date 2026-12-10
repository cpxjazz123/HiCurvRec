"""Write manual §63 layer records for the same-target arms (no training)."""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path('.').resolve()
TRAIN=ROOT/'results/stage0_build_parquet_2018/train.parquet'
TRAIN_SHA=hashlib.sha256(TRAIN.read_bytes()).hexdigest()

def entropy(counter):
    total=sum(counter.values()); vals=[c/total for c in counter.values() if c]
    return float(-sum(v*np.log2(v) for v in vals))

def build(arm):
    sid=ROOT/'results/stage2_RQ-VAE'/arm/'item_sids.json'
    data=json.loads(sid.read_text()); rows={k:tuple(v) for k,v in data.items()}
    digest=hashlib.sha256(sid.read_bytes()).hexdigest()
    l1=Counter(v[0] for v in rows.values())
    l2=Counter(v[:2] for v in rows.values())
    l3=Counter(v[:3] for v in rows.values())
    full=Counter(tuple(v) for v in rows.values())
    n=len(rows)
    return {
      'schema':'genrec.sid_layers/1','arm':arm,'run_id':None,
      'sid':{'path':str(sid),'sha256':digest},'stage2_run_id':None,
      'sid_path':str(sid),'sid_sha256':digest,
      'train_input':str(TRAIN),'train_input_sha256':TRAIN_SHA,
      'items':n,'pairs':131837,
      'l1_hard_er':None,
      'l1_pos_prefix_hit':None,'l1_neg_prefix_hit':None,
      'l1_distinct':len(l1),
      'distinct_l2_prefixes':len(l2),'distinct_trigrams':len(l3),'distinct_full':len(full),
      'l3_collision':1-len(l3)/n,'l4_collision':1-len(full)/n,
      'l3_refinement_gain_bits':None,'conditional_g3_bits':None,
      'entropy_bits':{'L1':entropy(l1),'L2':entropy(l2),'L3':entropy(l3),'L4':entropy(full)},
      'notes':{'l1_hard_er':'unavailable without encoder outputs; Phase 1 also null',
               'l1_prefix_hits':'diagnostic only, not measured',
               'l3_refinement_gain_bits':'not available from SID alone',
               'conditional_g3_bits':'not available from SID alone'},
    }

for arm in sys.argv[1:]:
    rec=build(arm); out=ROOT/'results/stage2_RQ-VAE'/arm/'stage2_metrics'/(rec['sid_sha256']+'.json')
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(rec,indent=2)+"\n")
    print('wrote',out)
