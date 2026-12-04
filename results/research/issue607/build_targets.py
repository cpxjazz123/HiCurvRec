from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('.').resolve()
def build(name, tree, module, outname):
    sys.path.insert(0, str(ROOT / tree))
    for key in list(sys.modules):
        if key in ('riccikernel','riccikernel_m3','curvdiff','curvdiff_m3'):
            del sys.modules[key]
    mod = __import__(module)
    graph = mod.GC.load_adjacency(mod.GC.repo_root().joinpath(*mod.GC.GRAPH_REL))
    ids = np.asarray(np.load(mod.GC.repo_root().joinpath(*mod.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
    arrays, identity = mod.build_target(graph, ids, calibration=mod.load_calibration())
    target, ident = mod.save_target(arrays, identity,
        target_path=ROOT/'results/research/issue607'/outname,
        identity_path=ROOT/'results/research/issue607'/(outname+'.identity.json'))
    print(json.dumps({'name':name,'target':str(target),'sha256':mod._sha256(target),
                      'identity':str(ident),'zero_diag':identity['zero_diag'],
                      'curvatures':identity['curvatures'],'beta_minus':identity['beta_minus'],
                      'beta_plus':identity['beta_plus'],'d_neg_sq_share':identity.get('d_neg_sq_share')},indent=2))
if __name__=='__main__':
    build('wedge','stage2_RQ-VAE/TIGER_2018_graphwedge_sepricci_rq','riccikernel','wedge_sep_coords.npz')
    build('m3','stage2_RQ-VAE/TIGER_2018_graphm3_sepricci_rq','riccikernel_m3','m3_sep_coords.npz')
