from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); ARM='TIGER_2018_graphrecip_geokernel_v9_rq'
LOGS=ROOT/'results/stage3_T5Train'/ARM/'logs/Amazon_2018_Instruments'
gens=sorted((p for p in LOGS.iterdir() if (p/'test_final.json').is_file()),key=lambda p:p.stat().st_mtime)
if not gens: raise SystemExit('no completed generation')
CAND=gens[-1]; GEN=CAND.name
REFS={
 'baseline_ref_m3_488_single':('TIGER_2018_graphm3_rq','Dec-02-2026_19-35-59',2468),
 'graphm3_v5_756':('TIGER_2018_graphm3_geokernel_v5_rq','Dec-06-2026_20-51-09',2296),
 'graphm3_v6_759':('TIGER_2018_graphm3_geokernel_v6_rq','Dec-06-2026_21-23-33',2273),
 'graphm3_579':('TIGER_2018_graphm3_riccisigned_v3_rq','Dec-04-2026_04-46-16',2366),
 
 
 'graphwedge_604':('TIGER_2018_graphwedge_orthogeospec_rq','Dec-04-2026_14-31-34',2611),
 'graphwedge_579':('TIGER_2018_graphwedge_riccisigned_v3_rq','Dec-04-2026_04-31-37',2610),
 'graphwedge_647':('TIGER_2018_graphwedge_overlapdamp_v2_rq','Dec-05-2026_15-47-53',2578),
 'graphwedge_739':('TIGER_2018_graphwedge_unified_rq','Dec-06-2026_16-41-28',2459),
 'graphwedge_741_v1':('TIGER_2018_graphwedge_geokernel_rq','Dec-06-2026_17-27-36',2478),
 'graphwedge_744_v2':('TIGER_2018_graphwedge_geokernel_v2_rq','Dec-06-2026_17-58-23',2479),
 'graphwedge_746_v3_batch4096':('TIGER_2018_graphwedge_geokernel_v3_rq','Dec-06-2026_18-33-28',2332),
 'graphwedge_748_v3_fixed':('TIGER_2018_graphwedge_geokernel_v3_rq','Dec-06-2026_19-01-05',2466),
 'graphwedge_749_v4':('TIGER_2018_graphwedge_geokernel_v4_rq','Dec-06-2026_19-23-21',2474),
 'graphrecip_500':('TIGER_2018_graphrecip_rq','Dec-02-2026_22-11-59',2132),
 'graphrecip_729':('TIGER_2018_graphrecip_unifiedcurv_rq','Dec-06-2026_14-03-34',2282),
 'graphrecip_734':('TIGER_2018_graphrecip_unifiedcurv_v4_rq','Dec-06-2026_15-54-00',2227),
 'graphrecip_v7_766':('TIGER_2018_graphrecip_geokernel_v7_rq','Dec-06-2026_22-18-16',2164),
 'graphrecip_v8_768':('TIGER_2018_graphrecip_geokernel_v8_rq','Dec-06-2026_22-46-46',2163),
 'base_rq':('TIGER_2018_base_rq','Nov-29-2026_17-30-44',2093),
 'r2_163':('TIGER_2018_graphcoord_rq','Dec-01-2026_15-53-24',2550),
 'r2_123':('TIGER_2018_beh_rq','Nov-29-2026_19-23-18',2566),
}
def trace(d):
 with np.load(d/'decode_trace.npz',allow_pickle=True) as z:
  return {k:np.asarray(z[k]) for k in ('hit','global_row','L1_survived','L2_survived','L3_survived')}
def summary(t):
 h=t['hit'].astype(bool); l1=t['L1_survived'].astype(bool); l2=t['L2_survived'].astype(bool); l3=t['L3_survived'].astype(bool)
 return {'hits':int(h.sum()),'rows':int(len(h)),'recall_at_10':float(h.mean()),'first_loss':{'L1':int((~l1).sum()),'L2':int((l1&~l2).sum()),'L3':int((l2&~l3).sum()),'full_SID':int((l3&~h).sum())},'conditional_L2_given_L1':float(l2[l1].mean()),'conditional_L3_given_L2':float(l3[l2].mean()),'zero_hit_share':{'L1':float((~l1).mean()),'L2':float((~l2).mean()),'L3':float((~l3).mean()),'full':float((~h).mean())}}
c=trace(CAND); final=json.loads((CAND/'test_final.json').read_text()); metrics=json.loads((ROOT/'results/research/issue772/stage2_metrics_recipv9.json').read_text())
out={'schema':'genrec.issue772.stage3_analysis/1','candidate':{'arm':ARM,'generation':GEN,'test_final_recall@10':final['test_recall@10'],'test_final_recall@5':final['test_recall@5'],'stage2_l1_hard_er':metrics['l1_hard_er'],'stage2_l3_collision':metrics['l3_collision'],'kernel':metrics['kernel'],**summary(c)},'references':{},'paired':{},'thresholds':{'baseline_ref_recip':2234.33}}
order=np.argsort(c['global_row']); base_rows=c['global_row'][order]; base_hit=c['hit'][order].astype(bool)
for name,(arm,gen,hits) in REFS.items():
 d=ROOT/'results/stage3_T5Train'/arm/'logs/Amazon_2018_Instruments'/gen
 if not (d/'decode_trace.npz').is_file(): continue
 t=trace(d); ref=summary(t); ref['expected_hits']=hits; ref['hits_match_expected']=int(ref['hits'])==hits
 out['references'][name]={'arm':arm,'generation':gen,**ref}
 idx=np.argsort(t['global_row']); h=t['hit'][idx].astype(bool)
 if np.array_equal(t['global_row'][idx],base_rows):
  out['paired'][name]={'candidate_hits':int(base_hit.sum()),'reference_hits':int(h.sum()),'delta_hits':int(base_hit.sum()-h.sum()),'delta_pp':float(100*(base_hit.mean()-h.mean())),'gained_rows':int((base_hit&~h).sum()),'lost_rows':int((~base_hit&h).sum())}
(ROOT/'results/research/issue772/STAGE3_ANALYSIS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['candidate'],indent=2)); print(json.dumps(out['paired'],indent=2))
