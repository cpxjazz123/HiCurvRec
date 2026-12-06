from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve()
MOTIFS={
 'graphwedge':{'arm':'TIGER_2018_graphwedge_orthogeospec_rq','gen':'Dec-04-2026_14-31-34','hits':2611,'baseline':2451,'issue':604,'r2':None,'identity':'results/research/issue579/graphwedge_target_identity.json','stage2':'results/research/issue604','identity_note':'kernel stats from #579 target; #604 adds orthogonal residual head'},
 'graphm4':{'arm':'TIGER_2018_graphm4_overlapdamp_v2_rq','gen':'Dec-05-2026_19-19-28','hits':2404,'baseline':2306,'issue':663,'r2':354,'identity':'results/research/issue663/graphm4_overlapdamp_v2_identity.json','stage2':'results/research/issue663'},
 'graphm3':{'arm':'TIGER_2018_graphm3_riccisigned_v3_rq','gen':'Dec-04-2026_04-46-16','hits':2366,'baseline':2301.33,'issue':579,'r2':271,'identity':'results/research/issue579/graphm3_target_identity.json','stage2':'results/research/issue579'},
 'graphrecip':{'arm':'TIGER_2018_graphrecip_unifiedcurv_rq','gen':'Dec-06-2026_14-03-34','hits':2282,'baseline':2234.33,'issue':729,'r2':381,'identity':'results/research/issue729/recip_unifiedcurv_identity.json','stage2':'results/research/issue729'},
}
def summary(path):
 with np.load(path,allow_pickle=True) as z:
  t={k:np.asarray(z[k]) for k in ('hit','L1_survived','L2_survived','L3_survived')}
 h=t['hit'].astype(bool); l1=t['L1_survived'].astype(bool); l2=t['L2_survived'].astype(bool); l3=t['L3_survived'].astype(bool)
 return {'rows':int(len(h)),'hits':int(h.sum()),'recall_at_10':float(h.mean()),
  'first_loss':{'L1':int((~l1).sum()),'L2':int((l1&~l2).sum()),'L3':int((l2&~l3).sum()),'full_SID':int((l3&~h).sum())},
  'conditional_L2_given_L1':float(l2[l1].mean()) if l1.any() else None,
  'conditional_L3_given_L2':float(l3[l2].mean()) if l2.any() else None,
  'zero_hit_share':{'L1':float((~l1).mean()),'L2':float((~l2).mean()),'L3':float((~l3).mean()),'full':float((~h).mean())}}
out={'schema':'genrec.issue738.motif_comparison/1','motifs':{}}
for name,m in MOTIFS.items():
 d=ROOT/'results/stage3_T5Train'/m['arm']/'logs/Amazon_2018_Instruments'/m['gen']
 ident=json.loads((ROOT/m['identity']).read_text()) if (ROOT/m['identity']).is_file() else {}
 out['motifs'][name]={**m,'generation_dir':str(d.relative_to(ROOT)),'trace':summary(d/'decode_trace.npz') if (d/'decode_trace.npz').is_file() else None,
  'curvatures':ident.get('curvatures'),'gain':ident.get('gain'),'beta_minus':ident.get('beta_minus'),'beta_plus':ident.get('beta_plus'),
  'kernel_weight_min':ident.get('kernel_weight_min',ident.get('kernel_min')),'kernel_weight_max':ident.get('kernel_weight_max',ident.get('kernel_max')),'kernel_weight_mean':ident.get('kernel_weight_mean',ident.get('kernel_mean')),'enhanced_share':ident.get('enhanced_share'),'damped_share':ident.get('damped_share'),
  'kernel_sph_min':ident.get('kernel_sph_min'),'kernel_sph_max':ident.get('kernel_sph_max'),'kernel_sph_mean':ident.get('kernel_sph_mean'),
  'jaccard_q10':ident.get('jaccard_q10'),'jaccard_q50':ident.get('jaccard_q50'),'jaccard_q90':ident.get('jaccard_q90'),'jaccard_mean':ident.get('jaccard_mean'),
  'relative_gain_pct':round(100*(m['hits']/m['baseline']-1),2)}
(ROOT/'results/research/issue738/COMPARISON.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
