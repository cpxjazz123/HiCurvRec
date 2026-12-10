"""Issue #1027: rebuild Tk at each motif's calibrated v23 gain, with Phase 1 valid coverage."""
import importlib.util, sys
from pathlib import Path
import numpy as np
CFG={
 'wedge':('TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq','geokernel_v22_wedge.py','undirected'),
 'm4':('TIGER_2018_graphm4_geokernel_phase3_sametarget_rq','geokernel_v20_m4.py','adjacency'),
 'm3':('TIGER_2018_graphm3_geokernel_phase3_sametarget_rq','geokernel_v23_m3.py','adjacency'),
 'recip':('TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq','geokernel_v23_recip.py','forward'),
 'ffl':('TIGER_2018_graphffl_geokernel_phase3_sametarget_rq','geokernel_v23_ffl.py','forward'),
}
T0={'wedge':'results/research/issue501/motif_wedge_coords.npz','m4':'results/research/issue495/motif_sq_coords.npz',
    'm3':'results/research/issue488/motif_tri_coords.npz','recip':'results/research/issue956/graphrecip_k64_base_coords.npz',
    'ffl':'results/research/issue498/motif_ffl_coords.npz'}
ROOT=Path('.').resolve()
for motif,(tree,mod,loader) in CFG.items():
    d=ROOT/'stage2_RQ-VAE'/tree; sys.path.insert(0,str(d))
    spec=importlib.util.spec_from_file_location(mod[:-3],d/mod); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    cal=m.load_calibration()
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
    gain=float(cal['gain'])
    arrays,ident=m.build_target(graph,np.asarray(cal['item_ids'],dtype=np.int64),calibration=cal,gain=gain)
    t0=np.load(ROOT/T0[motif],allow_pickle=False); t0valid=np.asarray(t0['valid'],dtype=bool)
    tkvalid=np.asarray(arrays['valid'],dtype=bool)
    missing=int((t0valid & ~tkvalid).sum())
    # fallback: rows undefined under the v23 construction copy T0 raw (residual 0)
    raw_tk=np.asarray(arrays['raw'],dtype=np.float64).copy()
    raw_t0=np.asarray(t0['raw'],dtype=np.float64)
    if missing:
        raw_tk[t0valid & ~tkvalid]=raw_t0[t0valid & ~tkvalid]
    out=dict(arrays); out['raw']=raw_tk
    out['valid']=t0valid.astype(np.uint8)
    out['tk_native_valid']=tkvalid.astype(np.uint8)
    out['fallback_rows']=np.asarray(missing,dtype=np.int64)
    out['gain']=np.asarray(gain,dtype=np.float64)
    np.savez_compressed(ROOT/f'results/research/issue1027/{motif}_tk_gain.npz',**out)
    print(motif,'gain',round(gain,6),'tk_native_valid',int(tkvalid.sum()),'phase1_valid',int(t0valid.sum()),
          'fallback_rows',missing,'kernel_active',ident.get('kernel_active'),'kmin',round(float(ident['kernel_min']),6),
          'kmax',round(float(ident['kernel_max']),6))
    sys.path.pop(0)
