"""Issue #1156: SID-layer record for the v60g Stage2 export (no training)."""
import hashlib, json
from collections import Counter
from pathlib import Path
RUN = Path('results/stage2_RQ-VAE/_runs/stage2_82847f81a9c145faa3cc8d207694c74d/TIGER_2018_graphrecip_v60_shape_rq/result')
SID = RUN / 'item_sids.json'
OUT = Path('results/stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/stage2_metrics') / (hashlib.sha256(SID.read_bytes()).hexdigest() + '.json')
def entropy(codes):
    n=len(codes); c=Counter(codes); import math
    return -sum(v/n*math.log2(v/n) for v in c.values())
def main():
    data=json.loads(SID.read_text()); rows={k:tuple(v) for k,v in data.items()}
    n=len(rows); levels=[]
    for i in range(4):
        codes=[v[i] for v in rows.values() if len(v)>i]
        uniq=len(set(codes)); levels.append({'level':i+1,'unique':uniq,'collision':1-uniq/max(n,1)})
    triples={tuple(v[:3]) for v in rows.values() if len(v)>=3}
    prefixes={tuple(v[:2]) for v in rows.values() if len(v)>=2}
    l1={v[0] for v in rows.values()}
    l2=[v[:2] for v in rows.values() if len(v)>=2]
    l3=[v[:3] for v in rows.values() if len(v)>=3]
    occ={}
    for i,name in enumerate(('l1','l2','l3'),1):
        c=Counter(v[i-1] for v in rows.values()); occ[name+'_unique']=len(c); occ[name+'_max_bucket']=max(c.values())
    train_hash=hashlib.sha256(Path('results/stage0_build_parquet_2018/train.parquet').read_bytes()).hexdigest()
    metrics=json.loads((RUN/'logs/training_metrics.jsonl').read_text().splitlines()[-1])
    protocol={'world_size':1,'batch_size_per_rank':1024,'global_batch_size':4096,'grad_accum':4,'epochs':1000,'seed':42,'last_epoch':1000,
              'collapse_min_ratio':0.7,'last_collapse_ratio':metrics.get('collapse_ratio'),'final_collision':1-len(triples)/max(n,1)}
    out={'schema':'genrec.sid_layers/1','issue':1156,'arm':'TIGER_2018_graphrecip_v60_shape_rq','run_id':'stage2_82847f81a9c145faa3cc8d207694c74d',
         'sid':{'path':str(SID),'sha256':hashlib.sha256(SID.read_bytes()).hexdigest()},'sid_path':str(SID),'sid_sha256':hashlib.sha256(SID.read_bytes()).hexdigest(),
         'train_input':'results/stage0_build_parquet_2018/train.parquet','train_input_sha256':train_hash,'items':n,'pairs':131837,
         'stage2_protocol':protocol,'l1_hard_er':None,'l1_pos_prefix_hit':None,'l1_neg_prefix_hit':None,
         'l1_distinct':len(l1),'distinct_l2_prefixes':len(prefixes),'distinct_trigrams':len(triples),'distinct_full':len({tuple(v) for v in rows.values()}),
         'l3_collision':1-len(triples)/max(n,1),'l4_collision':1-len({tuple(v) for v in rows.values()})/max(n,1),
         'levels':levels,'occupancy':occ,'entropy_bits':{'L1':entropy([v[0] for v in rows.values()]),'L2':entropy(l2),'L3':entropy(l3),'L4':entropy([tuple(v) for v in rows.values()])},
         'l3_refinement_gain_bits':None,'conditional_g3_bits':None,
         'notes':{'l1_hard_er':'unavailable without encoder outputs','l1_prefix_hits':'diagnostic only, not measured','l3_refinement_gain_bits':'not available from SID alone','conditional_g3_bits':'not available from SID alone'}}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(out,indent=2)+'\n')
    print(OUT); print(json.dumps({k:out[k] for k in ('items','l1_distinct','distinct_l2_prefixes','distinct_trigrams','l3_collision')},indent=2))
if __name__=='__main__': main()
