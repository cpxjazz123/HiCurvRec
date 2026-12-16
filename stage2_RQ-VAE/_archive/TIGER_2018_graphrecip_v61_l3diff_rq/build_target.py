"""Issue #1161: build the frozen v61 L3 diffusion target offline (no training)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

import graphcoord as GC
import v61_l3diff as D
import v61_target as T

ROOT = T.ROOT
TARGET = ROOT.joinpath(*T.TARGET_REL)
IDENTITY = ROOT.joinpath(*T.IDENTITY_REL)
PHASE1_TARGET = ROOT / 'results/research/issue500/motif_recip_coords.npz'


def main():
    graph = GC.load_adjacency(ROOT / 'assets/behavior_graph_2018/undirected.npz')
    with np.load(PHASE1_TARGET, allow_pickle=False) as data:
        t0 = np.asarray(data['coords'], dtype=np.float64)
        valid = np.asarray(data['valid'], dtype=np.uint8)
        item_ids = np.asarray(data['item_ids'], dtype=np.int64)
    result = D.build_target(graph, t0, eta=None)
    # The target container requires invalid rows to be exactly zero.
    masked = np.asarray(result['T_kappa'], dtype=np.float64).copy()
    masked[valid.astype(bool) == False] = 0.0
    result = dict(result)
    result['T_kappa'] = masked
    result['T_kappa_sha256'] = D._sha(masked)
    payload, identity = T.payload_from_diffusion(result, valid, item_ids)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TARGET, **payload)
    identity['target_path'] = str(TARGET)
    identity['target_sha256'] = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    IDENTITY.parent.mkdir(parents=True, exist_ok=True)
    IDENTITY.write_text(json.dumps(identity, indent=2) + '\n')
    print(json.dumps({'target': str(TARGET), 'identity': str(IDENTITY),
                      'T0_sha256': result['T0_sha256'], 'T_kappa_sha256': result['T_kappa_sha256'],
                      'zero_flow': result['zero_flow'], 'eta': result['eta'],
                      'degree_rho': result['degree_rho'], 't': result['t'],
                      'items': int(len(valid)), 'valid': int(valid.sum())}, indent=2))


if __name__ == '__main__':
    main()
