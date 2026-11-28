"""Issue #288 R04: the frozen margin for the L2-prefix ranking (q = c1 + c2).

The frozen rule is #287's: the margin is the median of (d_negative - d_positive) over the frozen
TIGER checkpoint's supervised representation and the frozen #274 pair index, computed once.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

REPO = Path('.').resolve()
OUT = REPO / 'results/research/issue288'
INDEX = REPO / 'results/research/issue274/pairs_index.npz'
SID = REPO / 'results/stage2_RQ-VAE/TIGER_RQ-VAE/item_sids.json'
CKPT = REPO / 'results/stage2_RQ-VAE/TIGER_RQ-VAE/rqvae_best.pth'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    data = np.load(INDEX)
    pos_b, pos_c, neg_d, neg_e = data['pos_b'], data['pos_c'], data['neg_d'], data['neg_e']
    codes = np.zeros((24587, 3), dtype=np.int64)
    raw = json.loads(SID.read_text())
    for item, value in raw.items():
        codes[int(item)] = [int(v) for v in value[:3]]
    payload = torch.load(CKPT, map_location='cpu', weights_only=False)
    state = payload.get('state_dict', payload)
    cbs = [state[f'rq.vq_layers.{i}.embed.weight'].float().numpy() for i in range(3)]
    q = cbs[0][codes[:, 0]] + cbs[1][codes[:, 1]]   # the L2 prefix: the first two levels
    d_pos = np.linalg.norm(q[pos_b] - q[pos_c], axis=1)
    d_neg = np.linalg.norm(q[neg_d] - q[neg_e], axis=1)
    gap = d_neg - d_pos
    margin = float(np.median(gap))
    out = {'schema': 'genrec.issue288.margin_r04/1',
           'rule': 'margin = median(d_negative - d_positive) over the frozen TIGER L2-prefix codewords '
                   'and the frozen #274 pair index (computed once, before the R04 run)',
           'supervised_representation': 'the L2 prefix q = c1 + c2 (the first two levels hard codewords)',
           'margin': margin,
           'd_positive_mean': round(float(d_pos.mean()), 6), 'd_negative_mean': round(float(d_neg.mean()), 6),
           'gap_median': round(float(np.median(gap)), 6),
           'share_positive_closer': round(float((gap > 0).mean()), 6), 'pairs': int(len(pos_b)),
           'inputs': {'index_sha256': sha(INDEX), 'sid_sha256': sha(SID), 'checkpoint_sha256': sha(CKPT)}}
    (OUT / 'MARGIN_R04.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
