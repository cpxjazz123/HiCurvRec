"""Issue #940: per-run Stage2 SID metrics (prefix-level + layer codes)."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

R = Path(sys.argv[1]); TAG = sys.argv[2]; OUT = Path('results/research/issue949')
sids = json.loads((R/'item_sids.json').read_text())
ids = sorted(sids, key=lambda k: int(k))
codes = np.array([[int(x) for x in sids[k]] for k in ids], dtype=np.int64)
n = len(ids); K = 256
l1 = codes[:, 0]
def layer(v):
    u, c = np.unique(v, return_counts=True)
    return len(u), float(c.max()/len(v)), float((c*(c-1)).sum()/(len(v)*(len(v)-1)))
nu1, mf1, cp1 = layer(l1)
p2 = len(np.unique(codes[:, :2], axis=0)); p3 = len(np.unique(codes[:, :3], axis=0))
p4 = len(np.unique(codes, axis=0))
occ = []
for k in range(codes.shape[1]):
    u = np.bincount(codes[:, k], minlength=K)
    occ.append({"layer": k+1, "used": int((u > 0).sum()), "K": K, "top1_share": float(u.max()/n)})
def entropy(x):
    h = np.bincount(x, minlength=K).astype(float); p = h[h > 0]/h.sum()
    return float(-(p*np.log(p)).sum())
def pnc(c):
    u, cnt = np.unique(c, return_counts=True); p = cnt/n
    return {"P": float((p**2).sum()), "N": len(u), "C": float((p*(1-p)).sum())}
m = {"schema": "genrec.issue940.stage2_metrics/1", "tag": TAG,
     "run_result_dir": str(R), "items": n, "K": K,
     "sid_sha256": hashlib.sha256((R/'item_sids.json').read_bytes()).hexdigest(),
     "l1_unique": nu1, "l1_collision": 1-nu1/n, "l1_top1_share": mf1,
     "prefix2_unique": p2, "prefix2_collision": 1-p2/n,
     "triple_unique": p3, "triple_collision": 1-p3/n,
     "prefix2_conditional_collision": cp1,
     "full4_unique": p4, "l1_hard_er": float(1-mf1),
     "occupancy": occ,
     "pnc": {"L1": pnc(l1), "L2": pnc(codes[:,1]), "L3": pnc(codes[:,2])},
     "entropy": {"L1": entropy(codes[:,0]), "L2": entropy(codes[:,1]), "L3": entropy(codes[:,2])},
     "entropy_norm": {f"L{i+1}": entropy(codes[:,i])/np.log(K) for i in range(3)}}
gc = R/'graphcoord_summary.json'
if gc.is_file():
    m["graphcoord_summary"] = json.loads(gc.read_text())
(OUT/f'STAGE2_METRICS_{TAG}.json').write_text(json.dumps(m, indent=2)+'\n')
print(json.dumps({k: m[k] for k in ('tag','items','sid_sha256','l1_unique','l1_collision','prefix2_collision','triple_collision','l1_hard_er')}, indent=1))
