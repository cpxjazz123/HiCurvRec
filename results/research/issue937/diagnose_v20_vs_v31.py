"""Issue #937: white-box comparison of the v20 and v31 m4 kernel/targets."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT = Path('.').resolve()
V31 = ROOT / 'stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v31_rq'
V20SRC = ROOT / 'results/stage2_RQ-VAE/_runs/stage2_0ea980d6231c447cbe76278d82c7367e/TIGER_2018_graphm4_geokernel_v20_rq/src'
sys.path.insert(0, str(V31))
import graphcoord as GC
import graphm4 as GM4
import geokernel_v31_m4 as K31
sys.path.insert(0, str(V20SRC))
# import the v20 module under its own name from the snapshot
import importlib.util as ilu
spec = ilu.spec_from_file_location('geokernel_v20_m4', V20SRC/'geokernel_v20_m4.py')
K20 = ilu.module_from_spec(spec); spec.loader.exec_module(K20)

def load(p):
    with np.load(p, allow_pickle=False) as z: return {k: np.asarray(z[k]) for k in z.files}
v20 = load(ROOT/'results/research/issue827/graphm4_geokernel_v20_coords.npz')
v31 = load(ROOT/'results/research/issue933/graphm4_geokernel_v31_coords.npz')

def procrustes(a, b, mask):
    a = np.asarray(a[mask], np.float64); b = np.asarray(b[mask], np.float64)
    a = a - a.mean(0); b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    rot = u @ vt
    aligned = a @ rot
    return float(np.linalg.norm(aligned - b) / max(np.linalg.norm(b), 1e-12))

mask = (v20['valid'].astype(bool) & v31['valid'].astype(bool))
cal = K31.load_calibration()
path = ROOT/'assets/behavior_graph_2018/undirected.npz'
with np.load(path, allow_pickle=False) as d:
    graph = sparse.csr_matrix((np.asarray(d['data'], np.float64),
                               np.asarray(d['indices'], np.int64),
                               np.asarray(d['indptr'], np.int64)),
                              shape=tuple(int(x) for x in d['shape']))
graph.sum_duplicates(); graph.sort_indices()
c = np.asarray(cal['curvatures'], np.float64)
gain = float(cal['gain'])
a = GM4.square_motif_adjacency(graph)
rows, cols, blocks = K31._edge_block_distances(a, cal)
sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(4))
sig = np.asarray(sigmas)
b = np.asarray(blocks, np.float64)
r = (b / sig.reshape(1,-1))**2
d_full = np.sqrt((b*b).sum(1)+1e-12)
q25, q35, q50 = (float(np.quantile(d_full,q)) for q in (0.25,0.35,0.50))
alpha20 = K20.asymmetry(c); scale20 = (1-alpha20)*q50+alpha20*q25
s_abs20 = 1-(d_full/(scale20+1e-12))**2
s_gl20 = 1-r.mean(1)
w20 = c/(np.abs(c).sum()+1e-30)
s_lo20 = (w20.reshape(1,-1)*(1-r)).sum(1)
z20 = K20.effective_abs_weight(c)*s_abs20 + K20.effective_norm_weight(c)*s_gl20 + K20.effective_local_weight(c)*s_lo20
amp20 = K20.amplitude(z20, c, gain)
k20 = np.exp(np.clip(K20.curvature_gain(c, gain)*amp20, -50, 50))
nm31 = K31.negative_mass(c); an31 = K31.anisotropy(c); mix31 = K31.blend(c)
scale31 = (1-nm31)*q50+nm31*q35
s_abs31 = 1-(d_full/(scale31+1e-12))**2
w31 = np.abs(c)/(np.abs(c).sum()+1e-30)
s_lo31 = (w31.reshape(1,-1)*(1-r)).sum(1)
z31 = (1/(1+an31))*s_abs31 + 0.5*s_gl20 + (0.5+0.5*mix31)*s_lo31
amp31 = K31.amplitude(z31, c, gain)
k31 = np.exp(np.clip(gain*amp31, -50, 50))

def stats(x):
    return {'min':float(x.min()),'q25':float(np.quantile(x,.25)),'q50':float(np.quantile(x,.5)),
            'q75':float(np.quantile(x,.75)),'max':float(x.max()),'mean':float(x.mean()),
            'std':float(x.std()),'enhanced_share':float((x>1).mean()),'damped_share':float((x<1).mean()),
            'dynamic_range':float(x.max()/x.min())}
out = {
 'schema':'genrec.issue937.v20_vs_v31/1',
 'calibration_same': {'path':str(cal['path']),'sha256':cal['sha256']},
 'curvatures': c.tolist(), 'gain':gain,
 'sigmas': list(sigmas),
 'v20_weights': {'abs':K20.effective_abs_weight(c),'norm':K20.effective_norm_weight(c),'local':K20.effective_local_weight(c),
                 'asymmetry':alpha20,'gate':K20.effective_local_gate(c),'score_transition':K20.score_transition(c),
                 'balanced_cap':K20.balanced_cap(gain)},
 'v31_weights': {'abs':1/(1+an31),'norm':0.5,'local':0.5+0.5*mix31,
                 'negative_mass':nm31,'anisotropy':an31,'blend':mix31},
 'v20_z': stats(z20), 'v31_z': stats(z31),
 'v20_amplitude': stats(amp20), 'v31_amplitude': stats(amp31),
 'v20_kernel': stats(k20), 'v31_kernel': stats(k31),
 'kernel_pearson': float(np.corrcoef(k20,k31)[0,1]),
 'target_procrustes_v20_vs_v31': procrustes(v20['coords'], v31['coords'], mask),
 'valid': int(mask.sum()),
 'v20_valid': int(v20['valid'].sum()), 'v31_valid': int(v31['valid'].sum()),
 'graphcoord_v20_sha256': __import__('hashlib').sha256((V20SRC/'graphcoord.py').read_bytes()).hexdigest(),
 'graphcoord_fresh_sha256': __import__('hashlib').sha256((ROOT/'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq/graphcoord.py').read_bytes()).hexdigest(),
}
(ROOT/'results/research/issue937/V20_VS_V31.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=1))
