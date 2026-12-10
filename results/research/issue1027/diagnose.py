import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
motif=sys.argv[1]; ROOT=Path('.').resolve()
T=ROOT/f'stage2_RQ-VAE/TIGER_2018_graph{motif}_geokernel_phase4_spectrum_rq'
sys.path.insert(0,str(T)); spec=importlib.util.spec_from_file_location('p4',T/'geokernel_phase4_spectrum.py'); K=importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
t0=K.frozen_arrays(); ids=np.asarray(t0['item_ids'],dtype=np.int64); valid=np.asarray(t0['valid'],dtype=bool)
a,ident=K.build_target(sparse.eye(len(ids),format='csr'),ids,gain=0.01)
tk=K._load(ROOT/'results/research/issue1027'/f'{motif}_tk_gain.npz')
x=np.asarray(a['coords'],dtype=np.float64); x0=np.asarray(t0['coords'],dtype=np.float64); xk=np.asarray(tk['coords'],dtype=np.float64)
def proc(a_,b_):
    u,_,vt=np.linalg.svd(a_[valid].T@b_[valid]); r=a_[valid]@u@vt-b_[valid]
    return float(np.linalg.norm(r)/max(np.linalg.norm(b_[valid]),1e-30))
u,s,_=np.linalg.svd(np.asarray(t0['raw'],dtype=np.float64),full_matrices=False)
raw_tk=np.asarray(tk['raw'],dtype=np.float64)
out={'schema':'genrec.issue1027.diagnosis/1','motif':motif,'top_k':8,'tk_gain':ident['tk_gain'],
 'tk_gain_source':ident['tk_gain_source'],'valid':int(valid.sum()),
 'tk_native_valid':int(np.asarray(tk['tk_native_valid']).sum()),
 'fallback_rows':int(ident['fallback_rows']),
 'tk_valid_rows_finite':bool(np.isfinite(raw_tk[valid]).all()),
 'energy_top8_fraction':float((s[:8]**2).sum()/(s**2).sum()),
 'projected_frobenius':float(ident['projected_frobenius']),
 'residual_frobenius':float(ident['residual_frobenius']),
 'procrustes_vs_phase1':proc(x,x0),'procrustes_vs_v23':proc(x,xk),
 'coords_min':float(x.min()),'coords_max':float(x.max()),
 'target_digest':ident['target_digest'],'t0_digest':str(t0['content_digest'].item())}
(ROOT/f'results/research/issue1027/DIAGNOSIS_{motif}.json').write_text(json.dumps(out,indent=2)+"\n")
print(motif,'gain',round(out['tk_gain'],5),'proc1',round(out['procrustes_vs_phase1'],4),
      'proc23',round(out['procrustes_vs_v23'],4),'fallback',out['fallback_rows'],'finite',out['tk_valid_rows_finite'])
