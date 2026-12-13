"""Issue #1170: Stage3 layer gate for the v62 SID (no replay)."""
from __future__ import annotations
import json
from pathlib import Path
BASE = json.loads(Path('results/research/issue1156/BASELINE_LAYERS.json').read_text())
SID_SHA = '1aed23ed9ba04d4bb173834d37a7a5dd545b0c708d03bd877161acdf7b3cc833'
ROOT = Path('results/stage3_T5Train/TIGER_2018_graphrecip_v62_prefanchor_rq/logs')

def newest():
    found=[]
    for p in ROOT.glob('*/*/test_final.json'):
        try: d=json.loads(p.read_text())
        except Exception: continue
        if d.get('sid_sha256')==SID_SHA:
            found.append((p.stat().st_mtime,p,d))
    if not found: raise SystemExit('NO_NEW_TEST_FINAL')
    return max(found,key=lambda x:x[0])

def main():
    _,p,d=newest(); h=d.get('layer_hits') or {}
    if not all(k in h for k in ('L1','L2','L3','full')):
        raise SystemExit('MISSING_LAYER_HITS')
    l1,l2,l3,full=[int(h[k]) for k in ('L1','L2','L3','full')]
    if l1 < BASE['L1']:
        status,label='V62_PREFIX_LEAK','NEGATIVE_VALID'
    elif full > BASE['full']:
        status,label='POSITIVE','STAGE1_A_PASS'
    else:
        status,label='NEGATIVE_VALID','NEGATIVE_VALID'
    out={
      'schema':'genrec.issue1170.result/1','test_final':str(p),
      'sid_sha256':d.get('sid_sha256'),'stage3_run_id':d.get('stage3_run_id'),
      'n_eval':d.get('n_eval'),'layer_hits':h,
      'test_recall@10':d.get('test_recall@10'),
      'baseline':BASE,
      'delta':{'L1':l1-BASE['L1'],'L2':l2-BASE['L2'],'L3':l3-BASE['L3'],'full':full-BASE['full']},
      'ratios':{'L2|L1':l2/l1 if l1 else None,'L3|L2':l3/l2 if l2 else None,'full|L3':full/l3 if l3 else None},
      'status':status,'label':label,
      'pass_l1':l1>=BASE['L1'],'pass_full':full>BASE['full'],
      'count_only':bool(d.get('count_only', True)),
      'half_split':{'status':'NOT_AVAILABLE_COUNT_ONLY','reason':'COUNT_ONLY has no per-query predictions'},
    }
    Path('results/research/issue1170/RESULT.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
