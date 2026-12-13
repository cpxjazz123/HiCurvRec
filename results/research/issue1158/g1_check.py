"""Issue #1158 G1: offline L1/L2 double-prefix freeze check (no training)."""
from __future__ import annotations
import json, sys
from pathlib import Path
PHASE1 = Path('results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json')
def load(p):
    d=json.loads(Path(p).read_text()); return [tuple(v) for v in d.values()]
def check(candidate):
    a=load(PHASE1); b=load(candidate)
    if len(a)!=len(b): return {'pass':False,'reason':'row count'}
    return {'schema':'genrec.issue1158.g1/1','items':len(a),'col1_mismatches':sum(x[0]!=y[0] for x,y in zip(a,b)),'col2_mismatches':sum(x[1]!=y[1] for x,y in zip(a,b)),'pass':all(x[:2]==y[:2] for x,y in zip(a,b))}
if __name__=='__main__': print(json.dumps({'phase1':str(PHASE1),'checks':{p:check(p) for p in sys.argv[1:]}},indent=2))
