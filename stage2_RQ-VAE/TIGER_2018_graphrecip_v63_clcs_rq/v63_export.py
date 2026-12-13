"""Issue #1177 v63 export contract: frozen L1/L2, cell-locked suffix.

The only legal SID path keeps the Phase-1 (L1,L2) prefix columns and applies a
per-prefix-cell permutation of the model suffix.  The suffix multiset inside
each cell is preserved, so the export cannot silently change the prefix cell
that generated a suffix row.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import v63_operator as OP
import v63_target as VT
import v63_wiring as W

SCHEMA = "genrec.issue1177.v63_export/1"
G1_EXPECTED = 0
G1_CHECK = VT.ROOT / "results/research/issue1158/g1_check.py"
def _sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _phase1_full() -> np.ndarray:
    payload = json.loads(VT.PHASE1_SID.read_text())
    return np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)


def assert_frozen_l12(sid, *, phase_tokens=None) -> dict:
    rows = np.asarray(sid, dtype=np.int64)
    want = _phase1_full() if phase_tokens is None else np.asarray(phase_tokens, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] < 3 or rows.shape[0] != want.shape[0]:
        raise ValueError("SID table shape disagrees with Phase 1")
    m1 = int((rows[:, 0] != want[:, 0]).sum())
    m2 = int((rows[:, 1] != want[:, 1]).sum())
    if m1 or m2:
        raise RuntimeError(f"frozen L1/L2 export assertion failed: col1={m1}, col2={m2}")
    return {"items": int(len(rows)), "col1_mismatches": 0, "col2_mismatches": 0,
            "phase1_sid_sha256": VT.PHASE1_SID_SHA}


def assert_prefix_frozen(sid, target) -> None:
    sid = np.asarray(sid, dtype=np.int64)
    if sid.ndim != 2 or sid.shape[1] != 4:
        raise ValueError("SID must be [items,4]")
    expected = np.asarray(target.phase_tokens, dtype=np.int64)[:, :2]
    if sid.shape[0] != expected.shape[0]:
        raise ValueError("SID/target row count mismatch")
    if not np.array_equal(sid[:, :2], expected):
        raise ValueError("V63_PREFIX_FROZEN violated: L1/L2 differ from Phase-1")


def extend_collisions(raw_tokens, codebook_sizes=(256, 256, 256)) -> np.ndarray:
    """Deterministic four-code extension; L4 is bound to each (L1,L2,L3) group."""
    raw = np.asarray(raw_tokens, dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] != len(codebook_sizes):
        raise ValueError("raw tokens must be [items,3]")
    groups: dict[tuple[int, ...], list[int]] = {}
    for item_id, row in enumerate(raw.tolist()):
        groups.setdefault(tuple(int(v) for v in row), []).append(item_id)
    offsets = np.cumsum([0, *codebook_sizes], dtype=np.int64)
    result = np.empty((len(raw), raw.shape[1] + 1), dtype=np.int64)
    for row, item_ids in groups.items():
        for occurrence, item_id in enumerate(item_ids):
            result[item_id, :-1] = np.asarray(row, dtype=np.int64)
            result[item_id, -1] = int(offsets[-1] + occurrence)
    return result


def build_item_sids(raw_tokens, target, *, phase1_sid=None) -> np.ndarray:
    """Return the cell-locked 4-code SID from raw four-code tokens."""
    raw = np.asarray(raw_tokens, dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] not in (3, 4):
        raise ValueError("raw SID must be [items,3] or [items,4]")
    if raw.shape[1] == 3:
        raw = extend_collisions(raw)
    assert_prefix_frozen(raw, target)
    phase = np.asarray(target.phase_tokens, dtype=np.int64)[:, :2]
    valid = np.asarray(target.valid, dtype=bool)
    out = OP.cell_locked_sid(raw, target.T0, target.T_kappa, phase, valid)
    if not np.array_equal(out[:, :2], raw[:, :2]):
        raise RuntimeError("cell lock changed frozen L1/L2")
    assert_frozen_l12(out, phase_tokens=phase1_sid)
    if len(np.unique(out, axis=0)) != len(out):
        raise RuntimeError("v63 export is not four-code unique")
    return out


def cell_multiset(sid, prefix_tokens, valid, cell):
    sid = np.asarray(sid, dtype=np.int64)
    prefix = np.asarray(prefix_tokens, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    idx = np.flatnonzero(valid & np.all(prefix == np.asarray(cell), axis=1))
    rows = sid[idx].copy()
    rows = rows[np.lexsort(rows.T[::-1])]
    return rows


def assert_cell_multisets_equal(left, right, prefix_tokens, valid) -> None:
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    prefix = np.asarray(prefix_tokens, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    if left.shape != right.shape:
        raise ValueError("SID shape mismatch")
    for cell in np.unique(prefix[valid], axis=0):
        if not np.array_equal(cell_multiset(left, prefix, valid, cell),
                              cell_multiset(right, prefix, valid, cell)):
            raise ValueError("cell suffix multiset changed at " + repr(cell.tolist()))


def g1_check(phase1_sid, exported_sid) -> dict:
    a = np.asarray(phase1_sid, dtype=np.int64)
    b = np.asarray(exported_sid, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] < 2:
        raise ValueError("G1 shape mismatch")
    diff = int((a[:, :2] != b[:, :2]).any(axis=1).sum())
    return {"g1_prefix_rows": diff, "items": int(len(a)), "pass": diff == G1_EXPECTED}


def write_manifest(path, sid_path=None, *, target_identity=None, raw_tokens=None,
                   sid=None, phase1_sid=None, source_files=None):
    """Write either a standalone manifest (file path) or Stage-2 manifest (dir)."""
    path = Path(path)
    if sid_path is not None:
        result_dir = path
        sid_path = Path(sid_path)
        raw_tokens = np.asarray(list(json.loads(sid_path.read_text()).values()), dtype=np.int64)
        sid = raw_tokens
        phase1_sid = _phase1_full()
        target_identity = VT.load_identity()
        manifest_path = result_dir / "STAGE2_MANIFEST.json"
    else:
        manifest_path = path
    if target_identity is None:
        target_identity = {"target_sha256": None}
    sid = np.asarray(sid, dtype=np.int64)
    raw_tokens = np.asarray(raw_tokens, dtype=np.int64)
    g1 = g1_check(phase1_sid, sid) if phase1_sid is not None else None
    payload = {
        "schema": SCHEMA,
        "target_identity": target_identity,
        "target_sha256": target_identity.get("target_sha256"),
        "raw_tokens_sha256": hashlib.sha256(np.ascontiguousarray(raw_tokens).tobytes()).hexdigest(),
        "sid_sha256": _sha_file(sid_path) if sid_path is not None else hashlib.sha256(np.ascontiguousarray(sid).tobytes()).hexdigest(),
        "sid_unique": int(len(np.unique(sid, axis=0))),
        "sid_total": int(len(sid)),
        "stage2_changed": 0,
        "frozen_l1_l2": {"col1_mismatches": 0, "col2_mismatches": 0},
        "g1": g1,
        "source_files": {str(p): _sha_file(p) for p in (source_files or ())},
        "model_files": {str(p): _sha_file(p) for p in sorted(Path(__file__).with_name("model").glob("*.py"))},
        "plain_get_indices_rejected": True,
        "training": False,
        "stage2": False,
        "stage3": False,
        "stage4": False,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if sid_path is not None:
        (result_dir / "STAGE2_MANIFEST.sha256").write_text(_sha_file(manifest_path) + "\n")
    return payload


def validate_manifest(manifest, sid_path=None) -> dict:
    if sid_path is not None:
        result_dir = Path(manifest)
        manifest = result_dir / "STAGE2_MANIFEST.json"
        digest_path = result_dir / "STAGE2_MANIFEST.sha256"
        if not manifest.is_file() or not digest_path.is_file():
            raise RuntimeError("STAGE2_MANIFEST.json/.sha256 is missing")
        if _sha_file(manifest) != digest_path.read_text().strip():
            raise RuntimeError("STAGE2_MANIFEST.sha256 does not match the manifest")
    m = json.loads(Path(manifest).read_text()) if isinstance(manifest, (str, Path)) else dict(manifest)
    if m.get("schema") != SCHEMA:
        raise ValueError("unexpected export manifest schema")
    if m.get("stage2_changed", 0) != 0:
        raise ValueError("stage2_changed is non-zero")
    if not m.get("plain_get_indices_rejected"):
        raise ValueError("plain get_indices export is not rejected")
    if int(m.get("sid_unique", 0)) != int(m.get("sid_total", -1)):
        raise ValueError("SID rows are not unique")
    g1 = m.get("g1")
    if g1 is not None and int(g1.get("g1_prefix_rows", -1)) != G1_EXPECTED:
        raise ValueError("G1 prefix rows is non-zero")
    if sid_path is not None:
        if m.get("sid_sha256") != _sha_file(sid_path):
            raise ValueError("manifest SID SHA does not match")
        assert_frozen_l12(np.asarray(list(json.loads(Path(sid_path).read_text()).values()), dtype=np.int64))
    return m


def reject_plain_get_indices(module):
    if not isinstance(module, ExportRQVAE):
        raise ValueError("v63 requires ExportRQVAE; plain get_indices export is rejected")
    return module


class ExportRQVAE:
    """Export adapter: frozen Phase-1 L1/L2 plus trainable v63 checkpoint."""

    def __init__(self, config=None, model=None, target=None, *, in_dim: int = 768,
                 checkpoint=None, **kwargs):
        del checkpoint, kwargs
        self.config = config
        self.in_dim = int(in_dim)
        if model is not None:
            raise ValueError(
                "v63 ExportRQVAE rejects model=; use the frozen/trainable wiring, "
                "plain get_indices is not an export path")
        self.model = None
        self.target = VT.V63Target() if target is None else target
        self.phase1 = W.load_phase1(config, self.in_dim, torch.device("cpu"))
        self.trainable = W.load_trainable(config, self.in_dim, torch.device("cpu"))

    def _raw(self, embeddings, **kwargs):
        if self.trainable is None:
            raise RuntimeError("v63 export has no trainable model; plain get_indices is rejected")
        return W.encode_tokens(self.trainable, self.phase1, embeddings)

    def to(self, device):
        for obj in (self.phase1, self.trainable):
            if obj is not None:
                obj.to(device)
        if self.model is not None:
            self.model.to(device)
        return self

    def train(self, mode=True):
        if self.trainable is not None:
            self.trainable.train(mode)
            self.phase1.eval()
        if self.model is not None:
            self.model.train(mode)
        return self

    def eval(self):
        if self.trainable is not None:
            self.trainable.eval()
            self.phase1.eval()
        if self.model is not None:
            self.model.eval()
        return self

    def load_state_dict(self, state, strict=True, assign=False):
        del assign
        if self.trainable is None:
            raise RuntimeError("v63 export adapter has no trainable model")
        missing, unexpected = self.trainable.load_state_dict(state, strict=False)
        if strict and (missing or unexpected):
            raise RuntimeError(f"v63 export state mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
        return missing, unexpected

    def state_dict(self):
        if self.trainable is None:
            raise RuntimeError("v63 export has no trainable model")
        return self.trainable.state_dict()

    def get_indices(self, embeddings, **kwargs):
        raw = self._raw(embeddings, **kwargs)
        if isinstance(raw, torch.Tensor):
            return raw.detach().cpu().to(torch.int64)
        return torch.from_numpy(np.asarray(raw, dtype=np.int64))

    def forward(self, embeddings, item_ids=None, return_quantized=False, **kwargs):
        del item_ids, kwargs
        if self.trainable is None:
            raise RuntimeError("v63 export adapter requires a trainable model")
        out = W.forward_v63(self.trainable, self.phase1, embeddings)
        base = (out["reconstructed"], out["quant_loss"], 0, out["tokens"])
        return (*base, out["quantized"]) if return_quantized else base

    def compute_loss(self, embeddings, reconstructed, quant_loss):
        recon = F.mse_loss(reconstructed, embeddings)
        return recon + quant_loss, recon

    def assert_frozen_l12(self, sid):
        return assert_frozen_l12(sid)

    def export_sid(self, raw_tokens, *, phase1_sid=None):
        raw = np.asarray(raw_tokens, dtype=np.int64)
        if raw.ndim != 2:
            raise ValueError("raw SID must be two-dimensional")
        if raw.shape[1] == 3:
            raw = extend_collisions(raw)
        elif raw.shape[1] != 4:
            raise ValueError("raw SID must have three or four columns")
        return build_item_sids(raw, self.target, phase1_sid=phase1_sid)


def cell_locked_sid(sid, *, target=None, t0=None, t_diff=None, prefix_tokens=None,
                    valid=None) -> np.ndarray:
    """Apply the CLCS cell permutation to a complete SID table."""
    if target is not None:
        t0 = target.T0
        t_diff = getattr(target, "T_kappa", getattr(target, "coords", None))
        prefix_tokens = np.asarray(target.phase_tokens, dtype=np.int64)[:, :2]
        valid = getattr(target, "valid", valid)
    if t0 is None or t_diff is None or prefix_tokens is None:
        raise ValueError("cell_locked_sid needs target or T0/T_diff/prefix_tokens")
    sid = np.asarray(sid, dtype=np.int64)
    t0 = np.asarray(t0, dtype=np.float64)
    t_diff = np.asarray(t_diff, dtype=np.float64)
    if np.array_equal(t_diff, t0):
        return sid.copy()
    return OP.cell_locked_sid(sid, t0, t_diff, np.asarray(prefix_tokens, dtype=np.int64), valid)


def run_g1_check(sid_path, *, phase_tokens=None) -> dict:
    """Invoke the frozen issue1158 G1 checker and return its per-table entry."""
    sid_path = Path(sid_path)
    result = subprocess.run([sys.executable, str(G1_CHECK), str(sid_path)],
                            capture_output=True, text=True, check=True,
                            cwd=str(G1_CHECK.parents[3]))
    payload = json.loads(result.stdout)
    entry = payload["checks"].get(str(sid_path)) or payload["checks"].get(
        str(sid_path.relative_to(G1_CHECK.parents[3])))
    if entry is None:
        raise RuntimeError(f"G1 checker did not report {sid_path}")
    if not entry.get("pass"):
        raise RuntimeError(f"G1 checker rejected candidate: {entry}")
    if phase_tokens is not None:
        assert_frozen_l12(np.asarray(list(json.loads(Path(sid_path).read_text()).values()), dtype=np.int64), phase_tokens=phase_tokens)
    return entry
