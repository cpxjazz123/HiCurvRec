"""Issue #290 §6.1A evidence: the assignment floor's effect on the frozen r48k2 export.

Re-exports the frozen r48k2 checkpoint twice from the *same* weights — the frozen plain argmin (the
historical SID protocol) and the framework's mandatory assignment floor — and reports the two
layer-metric sets (P/N/C) so the floor's materiality on the reference is measured, not asserted.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / 'stage2_RQ-VAE' / 'TIGER_r48c10_rq'
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(REPO))
import train_rqvae as R
from model import RQVAE
from tools.research.stage2.anticollapse.floor import constrained_assignment
from tools.issue252 import layer_metrics as lm
from tools.issue252.final_evaluation import load_sid
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
CKPT = REPO / 'results/research/issue139/_r2_download/57/rqvae_best.pth'
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

emb = R.maybe_apply_pca(R.load_embeddings(R.EMBEDDING_FILE), R.PCA_DIM, R.SEED)
all_emb = torch.from_numpy(emb).to(device)
config = R._tokenizer_config()
model = RQVAE(config, in_dim=emb.shape[1]).to(device)
state = torch.load(CKPT, map_location='cpu')
if isinstance(state, dict) and 'state_dict' in state:
    state = state['state_dict']
if any(k.startswith('module.') for k in state):
    state = {k[len('module.'):]: v for k, v in state.items()}
model.load_state_dict(state)
model.eval()

with torch.no_grad():
    encoded = model.encoder(all_emb)

def export(floored: bool):
    tokens = []
    residual = encoded
    reports = []
    with torch.no_grad():
        for level, vq in enumerate(model.rq.vq_layers):
            latent = residual.view(-1, vq.dim)
            cost = vq._distances(latent)
            if floored:
                assign, report = constrained_assignment(cost, 1)
                report = {k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in report.items()}
            else:
                assign = torch.argmin(cost, dim=-1)
                report = {'floor': 0, 'moves': 0}
            q = vq.get_code_embs()[assign].view(residual.shape)
            residual = residual - q
            tokens.append(assign)
            counts = torch.bincount(assign, minlength=vq.n_embed)
            report['used_codes'] = int((counts > 0).sum())
            report['min_count'] = int(counts.min())
            reports.append(report)
    tokens = torch.stack(tokens, dim=1).cpu().numpy()
    extended = R._extend_collisions(tokens, list(R.CODEBOOK_SIZE))
    return extended, reports

def sid_json(extended, path):
    payload = {str(i): [int(x) for x in row] for i, row in enumerate(extended.tolist())}
    path.write_text(json.dumps(payload))

examples = pq.read_table(REPO / 'results/stage0_build_parquet/valid.parquet',
                         columns=['history', 'seen_history', 'target']).to_pylist()

def metrics(extended, name):
    path = OUT / f'_ref_{name}.json'
    sid_json(extended, path)
    rows = load_sid(path, 24587, (256, 256, 256))
    val = lm.validation_metrics(rows, examples)
    cat = lm.catalogue_metrics(rows)
    P = float(val['l1_positive_hit_rate']); N = float(val['l1_negative_hit_probability'])
    C = float(cat['l3_collision'])
    return {'P': P, 'N': N, 'C': C, 'hard_er': P / N,
            'distinct_l3': int(cat.get('distinct_l3_triples', -1))}

plain, rep_plain = export(False)
floored, rep_floored = export(True)
m_plain = metrics(plain, 'plain')
m_floored = metrics(floored, 'floored')
out = {
    'schema': 'genrec.issue290.floored_reference/1',
    'ckpt': str(CKPT), 'ckpt_sha256': hashlib.sha256(CKPT.read_bytes()).hexdigest(),
    'plain_argmin': {'metrics': m_plain, 'reports': rep_plain},
    'floored': {'metrics': m_floored, 'reports': rep_floored},
    'historical_sid_sha256': '15011afdc98c03b1d5ee1d53fd856ad3f880b05d60ee800b7fe5b59a7c16ce03',
}
(OUT / 'FLOORED_REFERENCE.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
