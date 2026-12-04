import json
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); ARM='TIGER_2018_graphm3_boundeddual_v2_rq'; GEN='Dec-04-2026_22-22-29'
CAND=ROOT/'results/stage3_T5Train'/ARM/'logs/Amazon_2018_Instruments'/GEN
REFS={
 'graphwedge_R4_612':('TIGER_2018_graphwedge_subspace_a075_rq','Dec-04-2026_17-52-43'),
 'graphm3_488':('TIGER_2018_graphm3_rq','Dec-02-2026_19-35-59'),
 'graphm3_579':('TIGER_2018_graphm3_riccisigned_v3_rq','Dec-04-2026_04-46-16'),
 'graphm3_622':('TIGER_2018_graphm3_synergykernel_rq','Dec-04-2026_20-42-05'),
 'graphwedge_579_R5':('TIGER_2018_graphwedge_riccisigned_v3_rq','Dec-04-2026_04-31-37'),
 'graphwedge_604':('TIGER_2018_graphwedge_orthogeospec_rq','Dec-04-2026_14-31-34'),
 'graphwedge_R1_607':('TIGER_2018_graphwedge_sepricci_rq','Dec-04-2026_15-57-32'),
 'graphwedge_R3_610':('TIGER_2018_graphwedge_subspace_a050_rq','Dec-04-2026_17-26-21'),
 'dualgeospec_595':('TIGER_2018_graphwedge_dualgeospec_rq','Dec-04-2026_07-48-06'),
 'conformalpt_593':('TIGER_2018_graphwedge_conformalpt_rq','Dec-04-2026_11-51-58'),
 'curvhiercode_597':('TIGER_2018_graphwedge_curvhiercode_rq','Dec-04-2026_10-13-25'),
 'r2_163':('TIGER_2018_graphcoord_rq','Dec-01-2026_15-53-24'),
 'r2_123':('TIGER_2018_beh_rq','Nov-29-2026_19-23-18'),
 'base_rq':('TIGER_2018_base_rq','Nov-29-2026_17-30-44'),
}
def trace(d):
 with np.load(d/'decode_trace.npz',allow_pickle=True) as z:
  return {k:np.asarray(z[k]) for k in ('hit','global_row','L1_survived','L2_survived','L3_survived','L1_rank','L2_rank','L3_rank')}
def summary(t):
 h=t['hit'].astype(bool); l1=t['L1_survived'].astype(bool); l2=t['L2_survived'].astype(bool); l3=t['L3_survived'].astype(bool)
 first1=int((~l1).sum()); first2=int((l1 & ~l2).sum()); first3=int((l2 & ~l3).sum()); full=int((l3 & ~h).sum())
 return {'hits':int(h.sum()),'rows':int(len(h)),'recall_at_10':float(h.mean()),
 'first_loss':{'L1':first1,'L2':first2,'L3':first3,'full_SID':full},
 'conditional_L2_given_L1':float(l2[l1].mean()) if l1.any() else None,
 'conditional_L3_given_L2':float(l3[l2].mean()) if l2.any() else None,
 'conditional_full_given_L3':float(h[l3].mean()) if l3.any() else None}
c=trace(CAND); out={'schema':'genrec.issue604.stage3_analysis/1','candidate':{'arm':ARM,'generation':GEN,**summary(c)},'references':{},'paired':{}}
order=np.argsort(c['global_row']); base_rows=c['global_row'][order]; base_hit=c['hit'][order].astype(bool)
for name,(arm,gen) in REFS.items():
 d=ROOT/'results/stage3_T5Train'/arm/'logs/Amazon_2018_Instruments'/gen
 if not (d/'decode_trace.npz').is_file(): continue
 t=trace(d); out['references'][name]={'arm':arm,'generation':gen,**summary(t)}
 idx=np.argsort(t['global_row']); h=t['hit'][idx].astype(bool)
 if np.array_equal(t['global_row'][idx],base_rows):
  out['paired'][name]={'candidate_hits':int(base_hit.sum()),'reference_hits':int(h.sum()),'delta_hits':int(base_hit.sum()-h.sum()),'delta_pp':float(100*(base_hit.mean()-h.mean())),'gained_rows':int((base_hit & ~h).sum()),'lost_rows':int((~base_hit & h).sum())}
Path('results/research/issue627/stage3_analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['candidate'],indent=2)); print(json.dumps(out['paired'],indent=2))
