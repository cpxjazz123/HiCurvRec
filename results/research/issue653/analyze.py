import json
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); ARM='TIGER_2018_graphm3_rq'
GENS={'R-1':'Dec-05-2026_17-12-38','R-2':'Dec-05-2026_17-28-23','R-3':'Dec-05-2026_17-42-58','#488':'Dec-02-2026_19-35-59'}
def trace(g):
 with np.load(ROOT/'results/stage3_T5Train'/ARM/'logs/Amazon_2018_Instruments'/g/'decode_trace.npz',allow_pickle=True) as z:
  return {k:np.asarray(z[k]) for k in ('hit','global_row','L1_survived','L2_survived','L3_survived')}
def summary(t):
 h=t['hit'].astype(bool); l1=t['L1_survived'].astype(bool); l2=t['L2_survived'].astype(bool); l3=t['L3_survived'].astype(bool)
 fl={'L1':int((~l1).sum()),'L2':int((l1&~l2).sum()),'L3':int((l2&~l3).sum()),'full_SID':int((l3&~h).sum())}
 return {'hits':int(h.sum()),'rows':int(len(h)),'recall_at_10':float(h.mean()),'first_loss':fl,
  'zero_hit_share':{k:fl[k]/len(h) for k in fl},
  'conditional_L2_given_L1':float(l2[l1].mean()) if l1.any() else None,
  'conditional_L3_given_L2':float(l3[l2].mean()) if l2.any() else None,
  'conditional_full_given_L3':float(h[l3].mean()) if l3.any() else None}
out={'schema':'genrec.issue653.baseline_range/1','arm':ARM,'runs':{},'paired':{}}
traces={k:trace(v) for k,v in GENS.items()}
for k,t in traces.items(): out['runs'][k]=summary(t)
base=traces['#488']; bi=np.argsort(base['global_row']); bh=base['hit'][bi].astype(bool)
for k,t in traces.items():
 if k=='#488': continue
 ti=np.argsort(t['global_row']); h=t['hit'][ti].astype(bool)
 if np.array_equal(t['global_row'][ti],base['global_row'][bi]):
  out['paired'][k]={'reference_hits':int(bh.sum()),'candidate_hits':int(h.sum()),'delta_hits':int(h.sum()-bh.sum()),'delta_pp':float(100*(h.mean()-bh.mean())),'gained_rows':int((h&~bh).sum()),'lost_rows':int((~h&bh).sum())}
vals=[out['runs'][k]['hits'] for k in ('R-1','R-2','R-3')]
out['range']={'min':int(min(vals)),'max':int(max(vals)),'span':int(max(vals)-min(vals)),'with_488_min':int(min(vals+[out['runs']['#488']['hits']]))}
Path('results/research/issue653/analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'runs':{k:out['runs'][k]['hits'] for k in out['runs']},'range':out['range'],'paired':out['paired']},indent=2))
