from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())
def build(name, tree, module):
    sys.path.insert(0, str(ROOT / tree))
    mod = __import__(module)
    graph = mod.GC.load_adjacency(mod.GC.repo_root().joinpath(*mod.GC.GRAPH_REL))
    ids = np.asarray(np.load(mod.GC.repo_root().joinpath(*mod.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
    arrays, identity = mod.build_target(graph, ids, calibration=mod.load_calibration())
    target, ident = mod.save_target(arrays, identity)
    print(json.dumps({'name': name, 'target': str(target), 'sha256': mod._sha256(target), 'identity': str(ident), 'alpha_plus': identity.get('alpha_plus'), 'beta_minus': identity['beta_minus'], 'beta_plus': identity['beta_plus'], 'zero_diag': identity['zero_diag'], 'ksph': [identity['kernel_sph_min'], identity['kernel_sph_max']], 'ktot': [identity['kernel_weight_min'], identity['kernel_weight_max']]}, indent=2))
    return {'target': str(target), 'sha256': mod._sha256(target)}
def main():
    out = {'wedge': build('wedge', 'stage2_RQ-VAE/TIGER_2018_graphwedge_cauchyricci_rq', 'riccikernel'), 'm3': build('m3', 'stage2_RQ-VAE/TIGER_2018_graphm3_cauchyricci_rq', 'riccikernel_m3')}
    (ROOT / 'results/research/issue582/target_hashes.json').write_text(json.dumps(out, indent=2) + '\n')
if __name__ == '__main__': main()
