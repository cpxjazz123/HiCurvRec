import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
motif=sys.argv[1]; ROOT=Path('.').resolve()
T=ROOT/f'stage2_RQ-VAE/TIGER_2018_graph{motif}_geokernel_phase5_degen_rq'
sys.path.insert(0,str(T)); spec=importlib.util.spec_from_file_location('p5',T/'geokernel_phase5_degen.py'); K=importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
t0=K.frozen_arrays(); ids=np.asarray(t0['item_ids'],dtype=np.int64); valid=np.asarray(t0['valid'],dtype=bool)
a,ident=K.build_target(sparse.eye(len(ids),format='csr'),ids,gain=0.01)
tk=K._load(ROOT/'results/research/issue1027'/f'{motif}_tk_gain.npz')
x=np.asarray(a['coords'],dtype=np.float64); x0=np.asarray(t0['coords'],dtype=np.float64); xk=np.asarray(tk['coords'],dtype=np.float64)
def proc(a_,b_):
    u,_,vt=np.linalg.svd(a_[valid].T@b_[valid]); r=a_[valid]@u@vt-b_[valid]
    return float(np.linalg.norm(r)/max(np.linalg.norm(b_[valid]),1e-30))
u,s,_=np.linalg.svd(np.asarray(t0['raw'],dtype=np.float64),full_matrices=False)
groups,gaps=K.degenerate_groups(s)
out={'schema':'genrec.issue1030.diagnosis/1','motif':motif,'rel_gap_tol':0.01,
 'degen_dim':ident['degen_dim'],'separated_dim':ident['separated_dim'],
 'degen_energy_fraction':ident['degen_energy_fraction'],
 'degenerate_groups':ident['degenerate_groups'],
 'tk_gain':ident['tk_gain'],'fallback_rows':ident['fallback_rows'],
 'valid':ident['valid'],'tk_native_valid':ident['tk_valid_native'],
 'procrustes_vs_phase1':proc(x,x0),'procrustes_vs_v23':proc(x,xk),
 'coords_finite':bool(np.isfinite(x[valid]).all()),
 'target_digest':ident['target_digest'],'t0_digest':str(t0['content_digest'].item())}
(ROOT/f'results/research/issue1030/DIAGNOSIS_{motif}.json').write_text(json.dumps(out,indent=2)+"\n")
print(motif,'degen',out['degen_dim'],'sep',out['separated_dim'],'energy',round(out['degen_energy_fraction'],4),
      'proc1',round(out['procrustes_vs_phase1'],4),'proc23',round(out['procrustes_vs_v23'],4))
