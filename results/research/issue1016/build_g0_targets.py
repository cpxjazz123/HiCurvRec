"""Issue #1016: rebuild the five g=0 same-target files from the frozen Phase 1 targets."""
import importlib.util, sys
from pathlib import Path
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
CFG = {
 'wedge': ('TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq','geokernel_v22_wedge.py','results/research/issue501/motif_wedge_coords.npz'),
 'm4': ('TIGER_2018_graphm4_geokernel_phase3_sametarget_rq','geokernel_v20_m4.py','results/research/issue495/motif_sq_coords.npz'),
 'm3': ('TIGER_2018_graphm3_geokernel_phase3_sametarget_rq','geokernel_v23_m3.py','results/research/issue488/motif_tri_coords.npz'),
 'recip': ('TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq','geokernel_v23_recip.py','results/research/issue956/graphrecip_k64_base_coords.npz'),
 'ffl': ('TIGER_2018_graphffl_geokernel_phase3_sametarget_rq','geokernel_v23_ffl.py','results/research/issue498/motif_ffl_coords.npz'),
}
for motif, (tree, module, frozen) in CFG.items():
    tree_path = ROOT / 'stage2_RQ-VAE' / tree
    sys.path.insert(0, str(tree_path))
    spec = importlib.util.spec_from_file_location(module[:-3], tree_path / module)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    with __import__('numpy').load(ROOT / frozen, allow_pickle=False) as data:
        ids = __import__('numpy').asarray(data['item_ids'], dtype=__import__('numpy').int64)
        n = len(ids)
    arrays, identity = mod.build_target(sparse.eye(n, format='csr'), ids,
                                        calibration=mod.load_calibration(), gain=0.0)
    mod.save_target(arrays, identity)
    sys.path.pop(0)
    print('built', motif)
