"""Issue #576 wedge Stage3 analysis from the archived same-run trace."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
ARM = 'TIGER_2018_graphwedge_conformalpt_rq'
SID = max((ROOT / 'results/stage2_RQ-VAE/_runs').glob('*/' + ARM + '/result/item_sids.json'), key=lambda p: p.stat().st_mtime)
METRICS = ROOT / 'results/stage2_RQ-VAE' / ARM / 'stage2_metrics' / (hashlib.sha256(SID.read_bytes()).hexdigest() + '.json')
LOG_ROOT = ROOT / 'results/stage3_T5Train' / ARM / 'logs/Amazon_2018_Instruments'
REFS = {
    'graphwedge_501': ROOT / 'results/stage3_T5Train/TIGER_2018_graphwedge_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-41-45',
    'v3_579': ROOT / 'results/stage3_T5Train/TIGER_2018_graphwedge_riccisigned_v3_rq/logs/Amazon_2018_Instruments/Dec-04-2026_04-31-37',
    'dual_589': ROOT / 'results/stage3_T5Train/TIGER_2018_graphwedge_dualgeospec_rq/logs/Amazon_2018_Instruments/Dec-04-2026_07-48-06',
    'comp_591': ROOT / 'results/stage3_T5Train/TIGER_2018_graphwedge_compscaledricci_rq/logs/Amazon_2018_Instruments/Dec-04-2026_08-42-46',
    'comp_593': ROOT / 'results/stage3_T5Train/TIGER_2018_graphwedge_compscaledricci_v2_rq/logs/Amazon_2018_Instruments/Dec-04-2026_09-29-33',
    'comp_595': ROOT / 'results/stage3_T5Train/TIGER_2018_graphwedge_curvhiercode_rq/logs/Amazon_2018_Instruments/Dec-04-2026_10-13-25',
    'base_rq': ROOT / 'results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44',
    'r2_163': ROOT / 'results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-53-24',
    'r2_123': ROOT / 'results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18',
}
def generation():
    ready = [p for p in LOG_ROOT.iterdir() if (p / 'decode_trace.npz').is_file()]
    if not ready: raise SystemExit('no generation with decode_trace.npz')
    return max(ready, key=lambda p: p.stat().st_mtime)
def trace(path):
    with np.load(path / 'decode_trace.npz', allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in z.files if k not in ('identity_json','summary_json')}
def final(path): return json.loads((path / 'test_final.json').read_text())
def summary(t, f=None):
    rows=len(t['hit']); l1=int(t['L1_survived'].sum()); l2=int(t['L2_survived'].sum()); l3=int(t['L3_survived'].sum())
    final20=int(((t['hit']==1)&(t['sid_in_final']==1)).sum())
    counts={'L1':rows-l1,'L2':l1-l2,'L3':l2-l3,'full_SID':l3-final20,'item_hit':rows-int(t['hit'].sum())}
    ranks=t['L1_rank'][t['L1_rank']>=0]
    return {'n':rows,'hits':int(t['hit'].sum()),'recall@10':float(t['hit'].mean()),
            'recall@5':float(f['test_recall@5']) if f else None,
            'first_failure_counts':counts,'first_failure_share':{k:v/rows for k,v in counts.items()},
            'zero_hit_share_by_level':{'L1':1-l1/rows,'L2':1-l2/rows,'L3':1-l3/rows,'full_SID':1-final20/rows,'item':1-int(t['hit'].sum())/rows},
            'conditional_survival':{'L2_given_L1':l2/l1 if l1 else None,'L3_given_L2':l3/l2 if l2 else None,'full_given_L3':final20/l3 if l3 else None},
            'l1_margin':{'mean_rank':float(ranks.mean()) if len(ranks) else None,'median_rank':float(np.median(ranks)) if len(ranks) else None,'rank_lt20_share':float((ranks<20).mean()) if len(ranks) else None}}
def paired(c, r):
    h=np.asarray(c['hit'],bool); b=np.asarray(r['hit'],bool)
    return {'hits_candidate':int(h.sum()),'hits_reference':int(b.sum()),'hit_difference':int(h.sum()-b.sum()),'pp_difference':float(h.mean()-b.mean()),'candidate_only':int((h&~b).sum()),'reference_only':int((~h&b).sum()),'lost_rows':[int(i) for i in np.flatnonzero(~h&b)[:20]],'gained_rows':[int(i) for i in np.flatnonzero(h&~b)[:20]]}
def main():
    gen=generation(); cand=trace(gen); refs={n:trace(p) for n,p in REFS.items()}
    metrics=json.loads(METRICS.read_text()); validation=metrics['validation']
    stats=json.loads((ROOT/'results/research/issue579/graphwedge_target_identity.json').read_text())
    report={'schema':'genrec.issue597.stage3_analysis/1','candidate':str(gen.relative_to(ROOT)),
            'references':{n:str(p.relative_to(ROOT)) for n,p in REFS.items()},
            'candidate_summary':summary(cand,final(gen)),
            'reference_summary':{n:summary(t,final(REFS[n])) for n,t in refs.items()},
            'paired':{n:paired(cand,t) for n,t in refs.items()},
            'stage2_er':{'l1_positive_hit_rate':validation.get('l1_positive_hit_rate'),'l1_negative_hit_probability':validation.get('l1_negative_hit_probability'),'l1_hard_er':validation.get('l1_hard_er'),'er':(validation.get('l1_positive_hit_rate')/validation.get('l1_negative_hit_probability') if validation.get('l1_negative_hit_probability') else None)},
            'catalogue':metrics.get('catalogue'),'encoding_changes_vs_r2_163':metrics.get('encoding_changes_vs_r2_163'),
            'curvature_kernel':{k:stats[k] for k in ('curvatures','gain','beta_minus','beta_plus','sigma_fine','sigma_coarse','motif_edges','kernel_weight_min','kernel_weight_max','kernel_weight_mean','target_sha256','calibration_sha256')},
            'deflation':stats.get('deflation'),'y_sq_intermediates':{'status':'NOT_APPLICABLE','reason':'DeflatedRicciRQ has no square-cluster residual target'}}
    out=ROOT/'results/research/issue597/stage3_analysis.json'; out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'out':str(out),'generation':gen.name,'hits':report['candidate_summary']['hits'],'recall@10':report['candidate_summary']['recall@10'],'paired':{k:v['hit_difference'] for k,v in report['paired'].items()}},indent=2))
if __name__=='__main__': main()
