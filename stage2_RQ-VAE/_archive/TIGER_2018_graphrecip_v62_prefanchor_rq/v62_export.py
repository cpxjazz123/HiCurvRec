"""Issue #1167: prefix-anchored L3 export and four-code uniqueness checks."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import v62_wiring as W

PHASE1_SID = W._repo_root() / 'results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json'
PHASE1_SID_SHA = '221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0'
G1_CHECK = W._repo_root() / 'results/research/issue1158/g1_check.py'


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _phase1_full() -> np.ndarray:
    if _sha(PHASE1_SID) != PHASE1_SID_SHA:
        raise ValueError('Phase-1 SID sha256 mismatch')
    payload = json.loads(PHASE1_SID.read_text())
    return np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)


def _tokens() -> np.ndarray:
    return _phase1_full()[:, :3]


def assert_frozen_l12(sid: np.ndarray, *, phase_tokens: np.ndarray | None = None) -> dict:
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
    sid_path = Path(sid_path)
    result = subprocess.run([sys.executable, str(G1_CHECK), str(sid_path)],
                            capture_output=True, text=True, check=True, cwd=str(W._repo_root()))
    payload = json.loads(result.stdout)
    entry = payload['checks'].get(str(sid_path)) or payload['checks'].get(str(sid_path.relative_to(W._repo_root())))
    if entry is None:
        raise RuntimeError(f'G1 checker did not report {sid_path}')
    if not entry.get('pass'):
        raise RuntimeError(f'G1 checker rejected candidate: {entry}')
    if phase_tokens is not None:
        assert_frozen_l12(np.asarray(list(json.loads(sid_path.read_text()).values())),
                          phase_tokens=phase_tokens)
    return entry


class ExportRQVAE:
    """Export adapter: frozen Phase-1 L1/L2 plus trainable L3 checkpoint."""

    def __init__(self, config, *, in_dim: int = 768, checkpoint=None, **kwargs):
        del checkpoint, kwargs
        self.config = config
        self.in_dim = int(in_dim)
        self.phase1 = W.load_phase1(config, self.in_dim, torch.device("cpu"))
        self.trainable = W.load_trainable(config, self.in_dim, torch.device("cpu"))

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
            raise RuntimeError(f"v62 export state mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
        return missing, unexpected

    def state_dict(self):
        return self.trainable.state_dict()

    @torch.no_grad()
    def get_indices(self, embeddings, **kwargs):
        del kwargs
        return W.encode_tokens(self.trainable, self.phase1, embeddings)

    def forward(self, embeddings, item_ids=None, return_quantized=False, **kwargs):
        del item_ids, kwargs
        out = W.forward_v62(self.trainable, self.phase1, embeddings)
        base = (out["reconstructed"], out["quant_loss"], 0, out["tokens"])
        return (*base, out["quantized"]) if return_quantized else base

    def compute_loss(self, embeddings, reconstructed, quant_loss):
        recon = F.mse_loss(reconstructed, embeddings)
        return recon + quant_loss, recon


def zero_flow_tokens(result: dict, t0: np.ndarray, phase1_tokens: np.ndarray,
                     anchor_mask: np.ndarray) -> np.ndarray:
    """Carry a zero-flow target through to the export token stage.

    A zero-flow target must be bitwise T0; only then may the frozen Phase-1
    tokens be passed to ``extend_anchor_collisions``.  A moved target is a
    detectable failure, not a silent fixed-table pass.
    """
    target = np.asarray(result["T_v62"], dtype=np.float64)
    expected = np.asarray(t0, dtype=np.float64)
    anchor = np.asarray(anchor_mask, dtype=bool)
    if target.shape != expected.shape or anchor.shape != (target.shape[0],):
        raise ValueError("zero-flow target shape mismatch")
    if not bool(result.get("zero_flow", False)) or not np.array_equal(target, expected):
        raise RuntimeError("zero-flow target differs from T0; token export would not be Phase-1")
    tokens = np.asarray(phase1_tokens, dtype=np.int64).copy()
    if tokens.ndim != 2 or tokens.shape[1] != 3 or tokens.shape[0] != target.shape[0]:
        raise ValueError("zero-flow token shape mismatch")
    return tokens


def assert_anchor_freeze(sid: np.ndarray, phase1_sid: np.ndarray, anchor_mask: np.ndarray) -> dict:
    """Hard export assertions: anchor rows bitwise Phase-1; tail L1/L2 frozen."""
    sid = np.asarray(sid, dtype=np.int64)
    ref = np.asarray(phase1_sid, dtype=np.int64)
    anchor = np.asarray(anchor_mask, dtype=bool)
    if sid.shape != ref.shape or sid.ndim != 2 or sid.shape[1] != 4 or anchor.shape[0] != sid.shape[0]:
        raise ValueError("v62 SID/phase1/anchor shape mismatch")
    anchor_bad = int(np.any(sid[anchor] != ref[anchor], axis=1).sum()) if anchor.any() else 0
    tail = ~anchor
    col1 = int((sid[tail, 0] != ref[tail, 0]).sum()) if tail.any() else 0
    col2 = int((sid[tail, 1] != ref[tail, 1]).sum()) if tail.any() else 0
    if anchor_bad or col1 or col2:
        raise RuntimeError(
            f"v62 anchor/tail prefix freeze failed: anchor={anchor_bad}, col1={col1}, col2={col2}"
        )
    if len(np.unique(sid, axis=0)) != len(sid):
        raise RuntimeError("v62 full four-code SID is not globally unique")
    return {"items": int(len(sid)), "anchor_mismatches": anchor_bad,
            "tail_col1_mismatches": col1, "tail_col2_mismatches": col2,
            "unique": int(len(np.unique(sid, axis=0))),
            "anchor_count": int(anchor.sum()), "tail_count": int(tail.sum())}


def extend_anchor_collisions(raw_tokens: np.ndarray, phase1_sid: np.ndarray,
                             anchor_mask: np.ndarray, codebook_sizes: list[int]) -> np.ndarray:
    """Build a unique 4-code table; anchors keep the complete Phase-1 row.

    The zero-flow case is bitwise Phase 1 for the complete four-code table.
    Otherwise anchors are copied verbatim and only tail collision fields are
    assigned, preserving every anchored L4 and every tail L1/L2.
    """
    raw = np.asarray(raw_tokens, dtype=np.int64)
    ref = np.asarray(phase1_sid, dtype=np.int64)
    anchor = np.asarray(anchor_mask, dtype=bool)
    if raw.ndim != 2 or raw.shape[1] != len(codebook_sizes) or ref.shape != (raw.shape[0], 4):
        raise ValueError("v62 token/phase1 shape mismatch")
    if anchor.shape != (raw.shape[0],):
        raise ValueError("v62 anchor shape mismatch")
    if np.array_equal(raw, ref[:, :3]):
        return ref.copy()
    tail = ~anchor
    if np.any(raw[tail, :2] != ref[tail, :2]):
        raise RuntimeError("v62 tail L1/L2 drift before collision extension")
    result = np.zeros((len(raw), 4), dtype=np.int64)
    result[anchor] = ref[anchor]
    used: set[tuple[int, int, int, int]] = {tuple(int(v) for v in row) for row in result[anchor]}
    offset = int(np.cumsum([0, *codebook_sizes])[-1])
    groups: dict[tuple[int, ...], list[int]] = {}
    for item_id in np.flatnonzero(tail).tolist():
        groups.setdefault(tuple(int(v) for v in raw[item_id]), []).append(item_id)
    for row, item_ids in groups.items():
        for occurrence, item_id in enumerate(sorted(item_ids)):
            l4 = offset + occurrence
            candidate = (*row, l4)
            while candidate in used:
                l4 += 1
                candidate = (*row, l4)
            result[item_id] = np.asarray(candidate, dtype=np.int64)
            used.add(candidate)
    if len(np.unique(result, axis=0)) != len(result):
        raise RuntimeError("v62 anchor-aware collision extension failed to become unique")
    return result


def _default_anchor() -> np.ndarray:
    import v62_target as T
    return T.V62Target().anchor


def validate_manifest(result_dir: Path, sid_path: Path, *, anchor_mask: np.ndarray | None = None) -> dict:
    result_dir = Path(result_dir)
    manifest_path = result_dir / "STAGE2_MANIFEST.json"
    digest_path = result_dir / "STAGE2_MANIFEST.sha256"
    if not manifest_path.is_file() or not digest_path.is_file():
        raise RuntimeError("STAGE2_MANIFEST.json/.sha256 is missing")
    if _sha(manifest_path) != digest_path.read_text().strip():
        raise RuntimeError("STAGE2_MANIFEST.sha256 does not match the manifest")
    payload = json.loads(manifest_path.read_text())
    if payload.get("stage2_changed") != 0:
        raise RuntimeError("STAGE2_MANIFEST stage2_changed is not zero")
    if payload.get("sid_sha256") != _sha(Path(sid_path)):
        raise RuntimeError("STAGE2_MANIFEST sid_sha256 does not match the final SID")
    if payload.get("frozen_l1_l2", {}).get("col1_mismatches") != 0 or \
            payload.get("frozen_l1_l2", {}).get("col2_mismatches") != 0:
        raise RuntimeError("STAGE2_MANIFEST frozen L1/L2 audit failed")
    mask = _default_anchor() if anchor_mask is None else np.asarray(anchor_mask, dtype=bool)
    audit = assert_anchor_freeze(
        np.asarray(list(json.loads(Path(sid_path).read_text()).values()), dtype=np.int64),
        _phase1_full(), mask,
    )
    if payload.get("anchor_freeze", {}).get("anchor_mismatches") != 0:
        raise RuntimeError("STAGE2_MANIFEST anchor audit failed")
    return payload


def write_manifest(result_dir: Path, sid_path: Path, *, anchor_mask: np.ndarray | None = None,
                   source_files: tuple[Path, ...]) -> dict:
    result_dir = Path(result_dir)
    sid = np.asarray(list(json.loads(Path(sid_path).read_text()).values()), dtype=np.int64)
    phase1 = _phase1_full()
    anchor_mask = _default_anchor() if anchor_mask is None else np.asarray(anchor_mask, dtype=bool)
    audit = assert_anchor_freeze(sid, phase1, anchor_mask)
    g1 = run_g1_check(Path(sid_path))
    manifest = {
        "schema": "genrec.issue1167.v62_stage2_manifest/1",
        "sid_path": str(sid_path),
        "sid_sha256": _sha(Path(sid_path)),
        "phase1_sid_sha256": PHASE1_SID_SHA,
        "stage2_changed": 0,
        "anchor_freeze": audit,
        "frozen_l1_l2": {"col1_mismatches": audit["tail_col1_mismatches"],
                         "col2_mismatches": audit["tail_col2_mismatches"]},
        "g1": g1,
        "source_files": {str(p): _sha(Path(p)) for p in source_files},
        "model_files": {str(p): _sha(Path(p)) for p in sorted(Path(__file__).with_name("model").glob("*.py"))},
    }
    path = result_dir / "STAGE2_MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    (result_dir / "STAGE2_MANIFEST.sha256").write_text(_sha(path) + "\n")
    validate_manifest(result_dir, sid_path, anchor_mask=anchor_mask)
    return manifest
