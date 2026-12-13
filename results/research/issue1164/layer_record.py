"""Issue #1164: SID layer record and G2 Jaccard (read-only)."""
import hashlib,json,math
from collections import Counter
from pathlib import Path
SID=Path('results/stage2_RQ-VAE/_runs/stage2_3a6b5a07bf5543f583b08d8ab3032dce/TIGER_2018_graphrecip_v61_l3diff_rq/result/item_sids.json')
OUT=Path('results/stage2_RQ-VAE/TIGER_2018_graphrecip_v61_l3diff_rq/stage2_metrics')/(hashlib.sha256(SID.read_bytes()).hexdigest()+'.json')
PHASE=Path('results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json')
def load(p):
 d=json.loads(Path(p).read_text()); return [tuple(v) for k,v in d.items()]
def ent(c):
 n=len(c); cc=Counter(c); return -sum(v/n*math.log2(v/n) for v in cc.values())
def jac(a,b):
 a=set(a); b=set(b); return len(a&b)/len(a|b) if a|b else 1.0
data=load(SID); ref=load(PHASE); n=len(data); levels=[]
for i in range(4):
 codes=[v[i] for v in data]; u=len(set(codes)); levels.append({'level':i+1,'unique':u,'collision':1-u/n})
triples={v[:3] for v in data}; prefixes={v[:2] for v in data}
occ={}
for i,name in enumerate(('l1','l2','l3'),1):
 c=Counter(v[i-1] for v in data); occ[name+'_unique']=len(c); occ[name+'_max_bucket']=max(c.values())
train=Path('results/stage0_build_parquet_2018/train.parquet'); metrics=json.loads((SID.parent/'logs/training_metrics.jsonl').read_text().splitlines()[-1])
out={'schema':'genrec.sid_layers/1','issue':1164,'arm':'TIGER_2018_graphrecip_v61_l3diff_rq','run_id':'stage2_3a6b5a07bf5543f583b08d8ab3032dce',
'sid':{'path':str(SID),'sha256':hashlib.sha256(SID.read_bytes()).hexdigest()},'sid_path':str(SID),'sid_sha256':hashlib.sha256(SID.read_bytes()).hexdigest(),
'train_input':str(train),'train_input_sha256':hashlib.sha256(train.read_bytes()).hexdigest(),'items':n,'pairs':131837,
'stage2_protocol':{'world_size':1,'batch_size_per_rank':1024,'global_batch_size':4096,'grad_accum':4,'epochs':1000,'seed':42,'last_epoch':1000,'collapse_min_ratio':0.7,'last_collapse_ratio':metrics.get('collapse_ratio'),'final_collision':1-len(triples)/n},
'l1_hard_er':None,'l1_pos_prefix_hit':None,'l1_neg_prefix_hit':None,'l1_distinct':len({v[0] for v in data}),'distinct_l2_prefixes':len(prefixes),'distinct_trigrams':len(triples),'distinct_full':len(set(data)),
'l3_collision':1-len(triples)/n,'l4_collision':1-len(set(data))/n,'levels':levels,'occupancy':occ,
'entropy_bits':{'L1':ent([v[0] for v in data]),'L2':ent([v[:2] for v in data]),'L3':ent([v[:3] for v in data]),'L4':ent(data)},
'l3_refinement_gain_bits':None,'conditional_g3_bits':None,
'g2_jaccard':{'L1':jac({v[0] for v in data},{v[0] for v in ref}),'L2':jac({v[:2] for v in data},{v[:2] for v in ref}),'L3':jac({v[:3] for v in data},{v[:3] for v in ref})},
'notes':{'l1_hard_er':'unavailable without encoder outputs','l1_prefix_hits':'diagnostic only, not measured','l3_refinement_gain_bits':'not available from SID alone','conditional_g3_bits':'not available from SID alone'}}
OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(out,indent=2)+'\n'); print(OUT); print(json.dumps({'l3_collision':out['l3_collision'],'g2':out['g2_jaccard'],'items':n},indent=2))
