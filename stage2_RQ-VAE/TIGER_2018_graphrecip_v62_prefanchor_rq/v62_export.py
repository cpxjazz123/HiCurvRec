"""Issue #1167: prefix-anchored L3 export and four-code uniqueness checks."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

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


def write_manifest(result_dir: Path, sid_path: Path, *, anchor_mask: np.ndarray,
                   source_files: tuple[Path, ...]) -> dict:
    result_dir = Path(result_dir)
    sid = np.asarray(list(json.loads(Path(sid_path).read_text()).values()), dtype=np.int64)
    phase1 = _phase1_full()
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
    return manifest
