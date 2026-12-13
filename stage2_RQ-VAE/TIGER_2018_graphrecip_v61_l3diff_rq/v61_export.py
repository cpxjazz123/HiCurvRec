"""Issue #1161: frozen L1/L2 export adapter and G1 gate."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import v61_wiring as W


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


PHASE1_SID = W._repo_root() / 'results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json'
PHASE1_SID_SHA = '221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0'
G1_CHECK = W._repo_root() / 'results/research/issue1158/g1_check.py'


def _tokens() -> np.ndarray:
    if _sha(PHASE1_SID) != PHASE1_SID_SHA:
        raise ValueError('Phase-1 SID sha256 mismatch')
    payload = json.loads(PHASE1_SID.read_text())
    return np.asarray([[int(x) for x in payload[str(i)][:3]] for i in range(len(payload))],
                      dtype=np.int64)


def assert_frozen_l12(sid: np.ndarray, *, phase_tokens: np.ndarray | None = None) -> dict:
    """Hard G1 assertion: both L1 and L2 columns must equal Phase 1."""
    rows = np.asarray(sid, dtype=np.int64)
    want = _tokens() if phase_tokens is None else np.asarray(phase_tokens, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] < 3:
        raise ValueError('SID table shape is invalid')
    if rows.shape[0] != want.shape[0]:
        raise ValueError('SID table item count disagrees with Phase 1')
    m1 = int((rows[:, 0] != want[:, 0]).sum())
    m2 = int((rows[:, 1] != want[:, 1]).sum())
    if m1 or m2:
        raise RuntimeError(f'frozen L1/L2 export assertion failed: col1={m1}, col2={m2}')
    return {'items': int(len(rows)), 'col1_mismatches': 0, 'col2_mismatches': 0,
            'phase1_sid_sha256': PHASE1_SID_SHA}


def run_g1_check(sid_path: Path, *, phase_tokens: np.ndarray | None = None) -> dict:
    """Call the repository G1 checker and return its candidate entry."""
    sid_path = Path(sid_path)
    result = subprocess.run([sys.executable, str(G1_CHECK), str(sid_path)],
                            capture_output=True, text=True, check=True,
                            cwd=str(W._repo_root()))
    payload = json.loads(result.stdout)
    key = str(sid_path)
    entry = payload['checks'].get(key) or payload['checks'].get(str(sid_path.relative_to(W._repo_root())))
    if entry is None:
        raise RuntimeError(f'G1 checker did not report {sid_path}')
    if not entry.get('pass'):
        raise RuntimeError(f'G1 checker rejected candidate: {entry}')
    if phase_tokens is not None:
        assert_frozen_l12(np.asarray(list(json.loads(sid_path.read_text()).values())),
                          phase_tokens=phase_tokens)
    return entry


class ExportRQVAE:
    """Export-time adapter: frozen Phase-1 L1/L2 plus trainable L3 checkpoint."""

    def __init__(self, config, *, in_dim: int = 768, checkpoint=None, **kwargs):
        del kwargs
        self.config = config
        self.in_dim = int(in_dim)
        self.phase1 = W.load_phase1(config, self.in_dim, torch.device('cpu'))
        self.trainable = W.load_trainable(config, self.in_dim, torch.device('cpu'))

    def to(self, device):
        self.phase1.to(device)
        self.trainable.to(device)
        return self

    def train(self, mode=True):
        self.trainable.train(mode)
        self.phase1.eval()
        return self

    def eval(self):
        self.trainable.eval()
        self.phase1.eval()
        return self

    def load_state_dict(self, state, strict=True, assign=False):
        del assign
        missing, unexpected = self.trainable.load_state_dict(state, strict=False)
        if strict and (missing or unexpected):
            raise RuntimeError(f'v61 export state mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}')
        return missing, unexpected

    def state_dict(self):
        return self.trainable.state_dict()

    @torch.no_grad()
    def get_indices(self, embeddings, **kwargs):
        del kwargs
        return W.encode_tokens(self.trainable, self.phase1, embeddings)

    def forward(self, embeddings, item_ids=None, return_quantized=False, **kwargs):
        del item_ids, kwargs
        out = W.forward_v61(self.trainable, self.phase1, embeddings)
        base = (out['reconstructed'], out['quant_loss'], 0, out['tokens'])
        return (*base, out['quantized']) if return_quantized else base

    def compute_loss(self, embeddings, reconstructed, quant_loss):
        recon = F.mse_loss(reconstructed, embeddings)
        return recon + quant_loss, recon


def validate_manifest(result_dir: Path, sid_path: Path) -> dict:
    result_dir = Path(result_dir)
    manifest_path = result_dir / 'STAGE2_MANIFEST.json'
    digest_path = result_dir / 'STAGE2_MANIFEST.sha256'
    if not manifest_path.is_file() or not digest_path.is_file():
        raise RuntimeError('STAGE2_MANIFEST.json/.sha256 is missing')
    if _sha(manifest_path) != digest_path.read_text().strip():
        raise RuntimeError('STAGE2_MANIFEST.sha256 does not match the manifest')
    payload = json.loads(manifest_path.read_text())
    if payload.get('stage2_changed') != 0:
        raise RuntimeError('STAGE2_MANIFEST stage2_changed is not zero')
    if payload.get('sid_sha256') != _sha(Path(sid_path)):
        raise RuntimeError('STAGE2_MANIFEST sid_sha256 does not match the final SID')
    if payload.get('frozen_l1_l2', {}).get('col1_mismatches') != 0 or \
            payload.get('frozen_l1_l2', {}).get('col2_mismatches') != 0:
        raise RuntimeError('STAGE2_MANIFEST frozen L1/L2 audit failed')
    return payload


def write_manifest(result_dir: Path, sid_path: Path, *, source_files: tuple[Path, ...]) -> dict:
    result_dir = Path(result_dir)
    sid = np.asarray(list(json.loads(Path(sid_path).read_text()).values()), dtype=np.int64)
    audit = assert_frozen_l12(sid)
    g1 = run_g1_check(Path(sid_path))
    manifest = {
        'schema': 'genrec.issue1161.stage2_manifest/1',
        'sid_path': str(sid_path),
        'sid_sha256': _sha(Path(sid_path)),
        'phase1_sid_sha256': PHASE1_SID_SHA,
        'stage2_changed': 0,
        'frozen_l1_l2': audit,
        'g1': g1,
        'source_files': {str(p): _sha(Path(p)) for p in source_files},
        'model_files': {str(p): _sha(Path(p)) for p in sorted(Path(__file__).with_name('model').glob('*.py'))},
    }
    path = result_dir / 'STAGE2_MANIFEST.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    digest = _sha(path)
    (result_dir / 'STAGE2_MANIFEST.sha256').write_text(digest + '\n')
    validate_manifest(result_dir, sid_path)
    return manifest
