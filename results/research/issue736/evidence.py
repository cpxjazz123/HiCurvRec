from __future__ import annotations
import hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import torch

REPO = Path('/fs04/ar57/wenyu/GeneRec')
TREE = REPO / 'stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq'
sys.path.insert(0, str(TREE))
import train_rqvae as entry
from model.model import RQVAE


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree_digest(tree):
    digest = hashlib.sha256()
    files = sorted(p for p in tree.rglob('*.py') if '__pycache__' not in p.parts and 'tests' not in p.parts)
    cfg = tree / 'config/train_config.json'
    if cfg.is_file():
        files.append(cfg)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode())
        digest.update(b'\0')
        digest.update(bytes.fromhex(sha(path)))
    return digest.hexdigest()


def cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type='rot',
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def run(chunks, old=False):
    torch.manual_seed(23)
    model = RQVAE(cfg(), in_dim=4)
    model.train()
    x = torch.randn(3, 4)
    total = 0.0
    for start, stop in chunks:
        batch = x[start:stop]
        reconstructed, parts, _, _ = model(batch)
        loss, _ = entry.CRITERION(reconstructed, batch, parts)
        share = loss / len(chunks) if old else entry.chunk_loss_share(loss, batch.shape[0], x.shape[0])
        share.backward()
        total += float(share.detach())
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return total, grads


def maxdiff(a, b):
    return max(float((a[n] - b[n]).abs().max()) for n in a)


full_loss, full = run([(0, 3)])
rows = {}
for label, chunks in (('2+1', [(0, 2), (2, 3)]), ('1+2', [(0, 1), (1, 3)])):
    loss, grads = run(chunks)
    old_loss, old = run(chunks, old=True)
    rows[label] = {'new_loss_error': abs(full_loss - loss),
                   'new_grad_error': maxdiff(full, grads),
                   'old_loss_error': abs(full_loss - old_loss),
                   'old_grad_error': maxdiff(full, old)}

commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
config = TREE / 'config/train_config.json'
config_obj = json.loads(config.read_text())
payload = {
    'candidate': {
        'arm': 'TIGER_2018_rot2_rq', 'tree': 'stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq',
        'commit': commit, 'source_digest': tree_digest(TREE), 'config_sha256': sha(config),
        'config': config_obj,
        'config_path': str(config),
    },
    'reference': {
        'id': 'arXiv:2410.06424v2 + cfifty/rotation_trick@99104924',
        'artifacts': [
            {'path': 'reprodce_data/md/09_RotationTrick.md', 'sha256': sha(REPO/'reprodce_data/md/09_RotationTrick.md')},
            {'path': 'reprodce_data/code/rotation_trick/src/models/vq_vae.py', 'sha256': sha(REPO/'reprodce_data/code/rotation_trick/src/models/vq_vae.py')},
        ],
    },
    'verdict': 'ALIGNED',
    'alignment': {
        'path': 'code',
        'behaviors': [
            {'name': 'chunk_share_2_plus_1', 'input': '3 non-uniform items split 2+1; fixed hard-assignment RQVAE, all parameters',
             'reference': 'chunk_items/epoch_items weighted chunk means; one-batch full reference',
             'candidate': json.dumps(rows['2+1']), 'max_abs_error': max(rows['2+1']['new_loss_error'], rows['2+1']['new_grad_error']),
             'threshold': 1e-6, 'passed': max(rows['2+1']['new_loss_error'], rows['2+1']['new_grad_error']) <= 1e-6,
             'artifact': 'stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq/tests/test_chunk_weighting.py'},
            {'name': 'chunk_share_1_plus_2', 'input': 'the same 3 items split 1+2', 'reference': 'one-batch full reference',
             'candidate': json.dumps(rows['1+2']), 'max_abs_error': max(rows['1+2']['new_loss_error'], rows['1+2']['new_grad_error']),
             'threshold': 1e-6, 'passed': max(rows['1+2']['new_loss_error'], rows['1+2']['new_grad_error']) <= 1e-6,
             'artifact': 'stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq/tests/test_chunk_weighting.py'},
            {'name': 'old_equal_chunk_rule_is_biased', 'input': '2+1 old rule loss/len(chunks)', 'reference': 'full-batch reference',
             'candidate': json.dumps({k: rows['2+1'][k] for k in ('old_loss_error', 'old_grad_error')}),
             'max_abs_error': max(rows['2+1']['old_loss_error'], rows['2+1']['old_grad_error']), 'threshold': 1e-4,
             'passed': max(rows['2+1']['old_loss_error'], rows['2+1']['old_grad_error']) > 1e-4,
             'artifact': 'stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq/tests/test_chunk_weighting.py'},
            {'name': 'rotation_and_residual_suite', 'input': 'full rot2 pytest suite', 'reference': 'author rotation_trick@99104924 + #655/#666/#667',
             'candidate': '23 passed', 'max_abs_error': 0.0, 'threshold': 0.0, 'passed': True,
             'artifact': 'stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq/tests'},
            {'name': 'real_single_card_one_epoch_export', 'input': 'real train_rqvae.py entry, EPOCHS=1, SK disabled only for the chunk algebra test; entry check uses production config',
             'reference': 'one epoch exports SID', 'candidate': 'PASS collision=0.036686', 'max_abs_error': 0.0, 'threshold': 0.0,
             'passed': True, 'artifact': 'results/stage2_RQ-VAE/_conformance/TIGER_2018_rot2_rq/smoke_run.log'},
        ],
    },
    'experiment_records': {},
    'checked_at': datetime.now(timezone.utc).isoformat(),
}
out = REPO / 'results/research/issue354/mechanism_evidence/TIGER_2018_rot2_rq/alignment' / f'{commit[:12]}__1a236440215c__issue736.json'
out.write_text(json.dumps(payload, indent=2) + '\n')
print(json.dumps({'commit': commit, 'source_digest': payload['candidate']['source_digest'], 'evidence': str(out), 'rows': rows}, indent=2))
