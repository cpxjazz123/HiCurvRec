"""Issue #1025: build the v23 Tk inputs with the Phase 3 modules (read-only reference)."""
import importlib.util, sys, shutil
from pathlib import Path
import numpy as np
CFG={
 'wedge':('TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq','geokernel_v22_wedge.py','undirected'),
 'm4':('TIGER_2018_graphm4_geokernel_phase3_sametarget_rq','geokernel_v20_m4.py','adjacency'),
 'm3':('TIGER_2018_graphm3_geokernel_phase3_sametarget_rq','geokernel_v23_m3.py','adjacency'),
 'recip':('TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq','geokernel_v23_recip.py','forward'),
 'ffl':('TIGER_2018_graphffl_geokernel_phase3_sametarget_rq','geokernel_v23_ffl.py','forward'),
}
ROOT=Path('.').resolve()
for motif,(tree,mod,loader) in CFG.items():
    if motif=='recip':
        shutil.copyfile(ROOT/'results/research/issue1017/recip_gpos_coords.npz',ROOT/f'results/research/issue1025/recip_tk.npz')
        print('recip tk copied'); continue
    base=ROOT/'stage2_RQ-VAE'/tree; sys.path.insert(0,str(base))
    spec=importlib.util.spec_from_file_location(mod[:-3],base/mod); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    import graphcoord as GC
    if loader=='undirected':
        import graphwedge as M; graph=M.load_undirected(ROOT/'assets/behavior_graph_2018/undirected.npz')
    elif loader=='adjacency':
        graph=GC.load_adjacency(ROOT/'assets/behavior_graph_2018/undirected.npz')
    else:
        if motif=='recip':
            import graphrecip as M
        else:
            import graphffl as M
        graph=M.load_forward(ROOT/'assets/behavior_graph_2018/forward.npz')
    cal=m.load_calibration(); ids=np.asarray(cal['item_ids'],dtype=np.int64)
    arrays,ident=m.build_target(graph,ids,calibration=cal,gain=0.01)
    np.savez_compressed(ROOT/f'results/research/issue1025/{motif}_tk.npz',**arrays)
    print(motif,'tk built',ident.get('target_digest'))
    sys.path.pop(0)
