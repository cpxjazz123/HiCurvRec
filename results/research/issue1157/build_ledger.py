"""Issue #1157: read-only ledger of the v5x/v60 Stage-3 results."""
import json
from pathlib import Path
BASE=json.loads(Path('results/research/issue1156/BASELINE_LAYERS.json').read_text())
VARIANTS=['v51b','v52','v53','v54','v56','v57','v58','v59','v59b','v59c','v60e','v60g']
def latest(pat):
    ps=list(Path('results/stage3_T5Train').glob(f'*{pat}*/logs/Amazon_2018_Instruments/*/test_final.json'))
    if not ps: return None
    return max(ps,key=lambda p:p.stat().st_mtime)
def one(v):
    if v=='v60e':
        p=Path('results/stage3_T5Train/TIGER_2018_graphrecip_v60_shape_rq/logs/Amazon_2018_Instruments/Dec-13-2026_22-22-27/test_final.json')
        d=json.loads(p.read_text()); h=d.get('layer_hits') or {}
    elif v=='v60g':
        r=json.loads(Path('results/research/issue1156/RESULT.json').read_text()); h=r['layer_hits']; p=Path(r['test_final']); d=json.loads(p.read_text())
    else:
        p=latest(v); 
        if p is None: return {'id':v,'status':'NO_STAGE3_RESULT','test_final':None}
        d=json.loads(p.read_text()); h=d.get('layer_hits') or {}
    if not h: return {'id':v,'status':'NO_LAYER_HITS','test_final':str(p)}
    l1,l2,l3,full=int(h['L1']),int(h['L2']),int(h['L3']),int(h['full'])
    return {'id':v,'status':('VALID_NEGATIVE' if v=='v60g' else ('INVALID' if v=='v60e' else 'RECORDED')),
            'test_final':str(p),'sid_sha256':d.get('sid_sha256'),'L1':l1,'L2':l2,'L3':l3,'full':full,
            'delta':{'L1':l1-BASE['L1'],'L2':l2-BASE['L2'],'L3':l3-BASE['L3'],'full':full-BASE['full']},
            'L2|L1':l2/l1,'L3|L2':l3/l2,'full|L3':full/l3,
            'L3|L2_delta':l3/l2-BASE['L3|L2'],'full_delta_over_L1_delta':(full-BASE['full'])/(l1-BASE['L1']) if l1!=BASE['L1'] else None}
out={'schema':'genrec.issue1157.ledger/1','baseline':BASE,'variants':[one(v) for v in VARIANTS]}
Path('results/research/issue1157/LEDGER.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
