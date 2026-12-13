"""Issue #1154: v60 frozen-L1 export adapter and fail-fast manifest.

The framework's generic export check imports ``model.RQVAE``.  This adapter
replaces that class only after the trainer module has imported its plain RQVAE:
it loads a plain checkpoint for L2/L3 and keeps the Phase-1 L1 encoder/codebook
frozen, exactly like ``train_rqvae.encode_tokens``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import v60_wiring as W

PHASE1_SID = W._repo_root() / 'results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json'
PHASE1_SID_SHA = '221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0'


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def phase1_l1() -> np.ndarray:
    if _sha(PHASE1_SID) != PHASE1_SID_SHA:
        raise ValueError('Phase-1 SID sha256 mismatch')
    payload = json.loads(PHASE1_SID.read_text())
    return np.asarray([int(payload[str(i)][0]) for i in range(len(payload))], dtype=np.int64)


def assert_frozen_l1(sid: np.ndarray, *, phase_l1: np.ndarray | None = None) -> dict:
    """Raise if the final table's L1 column is not bitwise Phase 1."""
    rows = np.asarray(sid, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] < 3:
        raise ValueError('SID table shape is invalid')
    want = phase1_l1() if phase_l1 is None else np.asarray(phase_l1, dtype=np.int64)
    if rows.shape[0] != want.shape[0]:
        raise ValueError('SID table item count disagrees with Phase 1')
    mismatches = int((rows[:, 0] != want).sum())
    if mismatches:
        raise RuntimeError(f'frozen-L1 export assertion failed: {mismatches}/{len(rows)} mismatches')
    return {'items': int(len(rows)), 'l1_mismatches': 0, 'phase1_sid_sha256': PHASE1_SID_SHA}


class ExportRQVAE:
    """Export-time adapter: frozen Phase-1 L1 + trainable L2/L3 checkpoint."""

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
            raise RuntimeError(f'v60 export state mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}')
        return missing, unexpected

    def state_dict(self):
        return self.trainable.state_dict()

    @torch.no_grad()
    def get_indices(self, embeddings, **kwargs):
        del kwargs
        out = W.forward_v60(self.trainable, self.phase1, embeddings)
        return torch.cat([out['l1_tokens'].view(-1, 1), out['l2l3_tokens']], dim=1)

    def forward(self, embeddings, item_ids=None, return_quantized=False, **kwargs):
        del item_ids, kwargs
        out = W.forward_v60(self.trainable, self.phase1, embeddings)
        tokens = torch.cat([out['l1_tokens'].view(-1, 1), out['l2l3_tokens']], dim=1)
        base = (out['reconstructed'], out['quant_loss'], 0, tokens)
        return (*base, out['residual']) if return_quantized else base

    def compute_loss(self, embeddings, reconstructed, quant_loss):
        recon = F.mse_loss(reconstructed, embeddings)
        return recon + quant_loss, recon


def validate_manifest(result_dir: Path, sid_path: Path) -> dict:
    """Validate the exact manifest pair written by ``write_manifest``.

    A missing or stale ``STAGE2_MANIFEST.sha256`` is a hard failure: the final
    SID must be covered by a manifest whose own digest, SID digest and
    ``stage2_changed=0`` assertion all agree.
    """
    result_dir = Path(result_dir)
    manifest_path = result_dir / 'STAGE2_MANIFEST.json'
    digest_path = result_dir / 'STAGE2_MANIFEST.sha256'
    if not manifest_path.is_file() or not digest_path.is_file():
        raise RuntimeError('STAGE2_MANIFEST.json/.sha256 is missing')
    expected = digest_path.read_text().strip()
    actual = _sha(manifest_path)
    if actual != expected:
        raise RuntimeError('STAGE2_MANIFEST.sha256 does not match the manifest')
    payload = json.loads(manifest_path.read_text())
    if payload.get('stage2_changed') != 0:
        raise RuntimeError('STAGE2_MANIFEST stage2_changed is not zero')
    if payload.get('sid_sha256') != _sha(Path(sid_path)):
        raise RuntimeError('STAGE2_MANIFEST sid_sha256 does not match the final SID')
    if payload.get('frozen_l1', {}).get('l1_mismatches') != 0:
        raise RuntimeError('STAGE2_MANIFEST frozen-L1 audit failed')
    if payload.get('phase1_sid_sha256') != PHASE1_SID_SHA:
        raise RuntimeError('STAGE2_MANIFEST Phase-1 SID identity changed')
    return payload


def write_manifest(result_dir: Path, sid_path: Path, *, source_files: tuple[Path, ...]) -> dict:
    """Write STAGE2_MANIFEST.json/.sha256 and the frozen-L1 audit."""
    result_dir = Path(result_dir)
    sid = np.asarray(list(json.loads(Path(sid_path).read_text()).values()), dtype=np.int64)
    audit = assert_frozen_l1(sid)
    manifest = {
        'schema': 'genrec.issue1154.stage2_manifest/1',
        'sid_path': str(sid_path),
        'sid_sha256': _sha(Path(sid_path)),
        'phase1_sid_sha256': PHASE1_SID_SHA,
        'stage2_changed': 0,
        'frozen_l1': audit,
        'source_files': {str(p): _sha(Path(p)) for p in source_files},
        'model_files': {str(p): _sha(Path(p)) for p in sorted((Path(result_dir).parents[0] / 'src/model').glob('*.py'))} if (Path(result_dir).parents[0] / 'src/model').is_dir() else {},
    }
    path = result_dir / 'STAGE2_MANIFEST.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    digest = _sha(path)
    (result_dir / 'STAGE2_MANIFEST.sha256').write_text(digest + '\n')
    validate_manifest(result_dir, sid_path)
    return manifest
