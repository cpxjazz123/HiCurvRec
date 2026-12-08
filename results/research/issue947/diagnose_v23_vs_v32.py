"""Issue #947: v23 vs v32-shell kernel comparison on the graphm3 calibration."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT = Path('.').resolve()
TREE = ROOT / 'stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v33_rq'
sys.path.insert(0, str(TREE))
import graphm3 as GM3
import geokernel_v33_m3 as K

def load(p):
    with np.load(p, allow_pickle=False) as z: return {k: np.asarray(z[k]) for k in z.files}

def procrustes(a, b, mask):
    a = np.asarray(a[mask], np.float64); b = np.asarray(b[mask], np.float64)
    a -= a.mean(0); b -= b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    return float(np.linalg.norm(a @ (u @ vt) - b) / max(np.linalg.norm(b), 1e-12))

def stats(x):
    return {'min': float(x.min()), 'q25': float(np.quantile(x, .25)), 'q50': float(np.quantile(x, .5)),
            'q75': float(np.quantile(x, .75)), 'max': float(x.max()), 'mean': float(x.mean()),
            'std': float(x.std()), 'enhanced_share': float((x > 1).mean()),
            'damped_share': float((x < 1).mean()), 'dynamic_range': float(x.max()/x.min())}

v23 = load(ROOT/'results/research/issue839/graphm3_geokernel_v23_coords.npz')
v33 = load(ROOT/'results/research/issue947/graphm3_geokernel_v33_coords.npz')
i23 = json.loads((ROOT/'results/research/issue839/graphm3_geokernel_v23_identity.json').read_text())

cal = K.load_calibration()
path = ROOT/'assets/behavior_graph_2018/undirected.npz'
with np.load(path, allow_pickle=False) as d:
    graph = sparse.csr_matrix((np.asarray(d['data'], np.float64), np.asarray(d['indices'], np.int64),
                               np.asarray(d['indptr'], np.int64)), shape=tuple(int(x) for x in d['shape']))
graph.sum_duplicates(); graph.sort_indices()
c = np.asarray(cal['curvatures'], np.float64); gain = float(cal['gain'])
a = GM3.triangle_adjacency(graph)
rows, cols, blocks = K._edge_block_distances(a, cal)
sig = np.asarray([float(np.quantile(blocks[:, k], .5)) for k in range(4)])
z = K.score(blocks, sig, c)
amp23 = K.amplitude(z, c, gain)
k23 = np.exp(np.clip(gain*amp23, -50, 50))
# v32 shell = same v20 formula but unconditionally centred balanced branch
cap = K.balanced_cap(gain)
z_bal = z - float(np.median(z)); u = z_bal / K.robust_scale(z_bal)
f_bal = cap*u/(cap+np.abs(u)+1e-30)
w = K.score_transition(c); gate = K.effective_local_gate(c); alpha = K.asymmetry(c)
f_blend = (1-w)*f_bal + w*np.tanh(z)
amp_bal = (1-gate)*f_blend + gate*np.tanh(z)
m_asym = np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE*z, K.ENVELOPE_LO, K.ENVELOPE_HI)
amp32 = (1-alpha)*amp_bal + alpha*m_asym
k32 = np.exp(np.clip(gain*amp32, -50, 50))
mask = v23['valid'].astype(bool) & v33['valid'].astype(bool)
out = {
 'schema': 'genrec.issue947.v23_vs_v32_m3/1',
 'calibration': {'path': str(cal['path']), 'sha256': cal['sha256'], 'curvatures': c.tolist(),
                 'gain': gain, 'sigmas': sig.tolist(), 'anisotropy': K.anisotropy(c),
                 'score_transition': K.score_transition(c), 'asymmetry': K.asymmetry(c),
                 'balanced_cap': cap},
 'weights': {'abs': K.effective_abs_weight(c), 'norm': K.effective_norm_weight(c),
             'local': K.effective_local_weight(c)},
 'v23_amplitude': stats(amp23), 'v32_shell_amplitude': stats(amp32),
 'v23_kernel': stats(k23), 'v32_shell_kernel': stats(k32),
 'kernel_pearson': float(np.corrcoef(k23, k32)[0, 1]),
 'median_shift': float(np.median(z)),
 'valid': int(mask.sum()),
 'procrustes_v33_vs_v23': procrustes(v33['coords'], v23['coords'], mask),
 'procrustes_v33_vs_v13_target': procrustes(v33['coords'], v23['coords'], mask),
 'v23_identity_kernel': {k: i23[k] for k in ('kernel_min','kernel_q50','kernel_max','kernel_mean',
                                              'enhanced_share','damped_share')},
 'v23_identity_path': i23['target_path'],
 'graphcoord_v23_source_sha256': __import__('hashlib').sha256(
     (ROOT/'results/stage2_RQ-VAE/_runs/stage2_1b0ea505654247c9a775cc3b706c3112/TIGER_2018_graphm3_geokernel_v23_rq/src/graphcoord.py').read_bytes()).hexdigest(),
 'graphcoord_fresh_sha256': __import__('hashlib').sha256(
     (ROOT/'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq/graphcoord.py').read_bytes()).hexdigest(),
}
Path(ROOT/'results/research/issue947/V23_VS_V32_M3.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=1))
