"""Issue #1156: read the v60g in-test layer_hits and apply the four-way gate."""
import json
from pathlib import Path
ROOT=Path('.')
BASE=json.loads(Path('results/research/issue1156/BASELINE_LAYERS.json').read_text())
def newest():
    cands=[]
    for p in ROOT.glob('results/stage3_T5Train/TIGER_2018_graphrecip_v60_shape_rq/logs/*/*/test_final.json'):
        try: d=json.loads(p.read_text())
        except Exception: continue
        if d.get('sid_sha256')=='4df7bdb10c85d29b229a7c7bb9234740ae5c51d2b7d92e2b41d160d9fd48cd53': cands.append((p.stat().st_mtime,p,d))
    if not cands: raise SystemExit('NO_NEW_TEST_FINAL')
    return max(cands,key=lambda x:x[0])
def main():
    mtime,p,d=newest(); h=d.get('layer_hits') or {}
    need=('L1','L2','L3','full')
    if not all(k in h for k in need): raise SystemExit(f'MISSING_LAYER_HITS {p}')
    full=int(h['full']); l1=int(h['L1']); l2=int(h['L2']); l3=int(h['L3'])
    status='POSITIVE' if full>BASE['full'] and l1==BASE['L1'] else ('NEGATIVE' if l1==BASE['L1'] else 'INVALID')
    if l1!=BASE['L1']: status='INVALID'
    out={'schema':'genrec.issue1156.result/1','test_final':str(p),'mtime':mtime,'sid_sha256':d.get('sid_sha256'),'stage3_run':d.get('stage3_run_id'),
         'n_eval':d.get('n_eval'),'layer_hits':h,'test_recall@10':d.get('test_recall@10'),
         'baseline':BASE,'delta':{'L1':l1-BASE['L1'],'L2':l2-BASE['L2'],'L3':l3-BASE['L3'],'full':full-BASE['full']},
         'ratios':{'L2|L1':l2/l1 if l1 else None,'L3|L2':l3/l2 if l2 else None,'full|L3':full/l3 if l3 else None},
         'status':status,'half_split':{'status':'NOT_AVAILABLE_COUNT_ONLY','reason':'COUNT_ONLY has no per-query predictions; merged gate only'},
         'pass_full_gt_2136':full>2136}
    Path('results/research/issue1156/RESULT.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
