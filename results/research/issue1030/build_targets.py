import importlib.util, sys
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path('.').resolve()
for motif in ('wedge','m4','m3','recip','ffl'):
    d=ROOT/f'stage2_RQ-VAE/TIGER_2018_graph{motif}_geokernel_phase5_degen_rq'
    sys.path.insert(0,str(d)); spec=importlib.util.spec_from_file_location('p5_'+motif,d/'geokernel_phase5_degen.py')
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    t0=m.frozen_arrays(); ids=np.asarray(t0['item_ids'],dtype=np.int64); n=len(ids)
    g=sparse.eye(n,format='csr')
    a0,i0=m.build_target(g,ids,gain=0.0); a1,i1=m.build_target(g,ids,gain=0.01)
    m.save_target(a1,i1); ident=m.load_identity()
    np.savez_compressed(ROOT/f'results/research/issue1030/{motif}_gpos.npz',**a1)
    print(motif,'g0',i0['target_digest']==str(t0['content_digest'].item()),'degen',ident['degen_dim'],
          'sep',ident['separated_dim'],'energy',round(ident['degen_energy_fraction'],4),
          'valid',ident['valid'],'gain',round(ident['tk_gain'],5),'fallback',ident['fallback_rows'])
    sys.path.pop(0)
