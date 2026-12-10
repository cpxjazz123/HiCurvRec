"""Issue #1025/#1027: save the Phase 4 g>0 target (trainer input) and record g=0 equality."""
import importlib.util, sys
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path('.').resolve()
for motif in ('wedge','m4','m3','recip','ffl'):
    d=ROOT/f'stage2_RQ-VAE/TIGER_2018_graph{motif}_geokernel_phase4_spectrum_rq'
    sys.path.insert(0,str(d))
    spec=importlib.util.spec_from_file_location('p4_'+motif,d/'geokernel_phase4_spectrum.py')
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    t0=m.frozen_arrays(); ids=np.asarray(t0['item_ids'],dtype=np.int64); n=len(ids)
    graph=sparse.eye(n,format='csr')
    a0,i0=m.build_target(graph,ids,gain=0.0)
    a1,i1=m.build_target(graph,ids,gain=0.01)
    # the trainer consumes the g>0 target; g=0 equality is asserted, not trained on
    m.save_target(a1,i1)
    ident=m.load_identity()
    np.savez_compressed(ROOT/f'results/research/issue1027/{motif}_gpos.npz',**a1)
    print(motif,'g0_equal',i0['target_digest']==str(t0['content_digest'].item()),
          'gpos_digest',i1['target_digest'][:16],'valid',int(np.asarray(a1['valid']).sum()),
          'tk_gain',ident.get('tk_gain'),'fallback',ident.get('fallback_rows'),
          'k',i1['top_k'],'finite',bool(np.isfinite(a1['coords']).all()))
    sys.path.pop(0)
