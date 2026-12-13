"""Issue #1164: Stage3 layer hits and four-way gate."""
import json
from pathlib import Path
BASE=json.loads(Path('results/research/issue1156/BASELINE_LAYERS.json').read_text())
SID_SHA='664a31f9cb0a68f46e6e3ac4bc060ed32a8c1875ecd07c05bdeb442d25ab503c'
def newest():
    ps=[]
    for p in Path('results/stage3_T5Train/TIGER_2018_graphrecip_v61_l3diff_rq/logs').glob('*/*/test_final.json'):
        try: d=json.loads(p.read_text())
        except Exception: continue
        if d.get('sid_sha256')==SID_SHA: ps.append((p.stat().st_mtime,p,d))
    if not ps: raise SystemExit('NO_NEW_TEST_FINAL')
    return max(ps,key=lambda x:x[0])
def main():
    mtime,p,d=newest(); h=d.get('layer_hits') or {}
    need=('L1','L2','L3','full')
    if not all(k in h for k in need): raise SystemExit('MISSING_LAYER_HITS')
    l1,l2,l3,full=[int(h[k]) for k in need]
    if l1<BASE['L1']:
        status='V61_PREFIX_LEAK'; label='NEGATIVE_VALID'
    elif full>BASE['full']:
        status='POSITIVE'; label='STAGE1_A_PASS'
    else:
        status='NEGATIVE_VALID'; label='NEGATIVE_VALID'
    out={'schema':'genrec.issue1164.result/1','test_final':str(p),'sid_sha256':d.get('sid_sha256'),'stage3_run_id':d.get('stage3_run_id'),
         'n_eval':d.get('n_eval'),'layer_hits':h,'test_recall@10':d.get('test_recall@10'),
         'baseline':BASE,'delta':{'L1':l1-BASE['L1'],'L2':l2-BASE['L2'],'L3':l3-BASE['L3'],'full':full-BASE['full']},
         'ratios':{'L2|L1':l2/l1 if l1 else None,'L3|L2':l3/l2 if l2 else None,'full|L3':full/l3 if l3 else None},
         'status':status,'label':label,'pass_l1':l1>=BASE['L1'],'pass_full':full>BASE['full'],
         'half_split':{'status':'NOT_AVAILABLE_COUNT_ONLY','reason':'COUNT_ONLY has no per-query predictions; merged gate only'}}
    Path('results/research/issue1164/RESULT.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
