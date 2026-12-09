"""Read-only diagnostics for the Issue #998 FlexCode formal run."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

REPO = Path('/fs04/ar57/wenyu/GeneRec')
TREE = REPO / 'stage2_RQ-VAE/reproduce/TIGER_2018_flexcode_rq'
RUN = Path(sys.argv[1])
sys.path.insert(0, str(TREE))
import train_rqvae as trainer
from model.model import RQVAE
import diagnostics

ckpt = torch.load(RUN / 'rqvae_best.pth', map_location='cpu', weights_only=False)
st = ckpt['flexcode']['input_stats']
sem_raw, col_raw = trainer.load_semantic(), trainer.load_collaborative()
pop = torch.from_numpy(trainer.item_popularity()).float()
sem = torch.from_numpy((sem_raw - np.asarray(st['semantic_mean'])) / np.asarray(st['semantic_std'])).float()
col = torch.from_numpy((col_raw - np.asarray(st['collaborative_mean'])) / np.asarray(st['collaborative_std'])).float()
model = RQVAE(trainer._tokenizer_config(), in_dim=sem.shape[1], col_dim=col.shape[1])
model.load_state_dict(ckpt['state_dict'], strict=False); model.eval()
with torch.no_grad():
    diag = diagnostics.all_diagnostics(model, sem, col, pop)
    tokens = model.get_indices(sem, col, pop).numpy().astype(np.int64)
    g, alpha = model.budget(pop)
exported = np.load(RUN / 'sids_for_hgrec.npy').astype(np.int64)[:, :3]
differing = int((tokens != exported).any(axis=1).sum())
g_np = g.detach().numpy(); split = np.floor(g_np * 3).clip(0, 3).astype(int)
uniq3 = len(np.unique(exported, axis=0))
payload = {
    'stage2_budget_epochs': 1000,
    'config_sha256': trainer.CONFIG.sha256,
    'checkpoint_sha256': hashlib.sha256((RUN/'rqvae_best.pth').read_bytes()).hexdigest(),
    'sid_sha256': hashlib.sha256((RUN/'item_sids.json').read_bytes()).hexdigest(),
    'items': int(len(g_np)),
    'reload_differing_items': differing,
    'mixed_collision': 1.0 - uniq3 / len(exported),
    'mixed_occupancy': [int(len(np.unique(exported[:, i]))) for i in range(3)],
    'g': {'min': float(g_np.min()), 'max': float(g_np.max()), 'mean': float(g_np.mean()),
          'histogram': np.histogram(g_np, bins=10, range=(0.0, 1.0))[0].tolist(),
          'edges': [i / 10 for i in range(11)]},
    'budget': {'L_CF_counts': {str(k): int((split == k).sum()) for k in range(4)},
               'L_SEM_counts': {str(3 - k): int((split == k).sum()) for k in range(4)},
               'token_order': 'CF prefix then SEM prefix'},
    'semantic': diag['semantic'], 'collaborative': diag['collaborative'],
    'combined': diag['combined'],
}
(REPO/'results/research/issue998/formal_diagnostics.json').write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps({k: payload[k] for k in
                  ('sid_sha256','checkpoint_sha256','reload_differing_items','mixed_collision',
                   'mixed_occupancy','g','budget','combined')}, indent=1))
