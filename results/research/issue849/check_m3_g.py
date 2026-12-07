import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(TREE)); sys.path.insert(0, str(REPO/"results/research/issue849"))
import zero_diag as ZD
import graphcoord as GC
import diagnose_v24 as D
a, meta = D.load_adj("m3")
g1 = D.diffusion(a, 0.5, "sym")
_, g2, deg2 = ZD.zero_diag_diffusion_matrix(a)
print("g1 nnz", g1.nnz, "g2 nnz", g2.nnz)
diff = (g1 - g2).tocsr()
print("diff nnz", diff.nnz, "max", float(np.abs(diff.data).max()) if diff.nnz else 0.0)
print("diag1", float(np.abs(g1.diagonal()).max()), "diag2", float(np.abs(g2.diagonal()).max()))
raw1 = GC.truncated_svd(g1, rank=32, seed=42)
raw2 = GC.truncated_svd(g2, rank=32, seed=42)
print("raw diff", float(np.abs(raw1-raw2).max()))
