"""Issue #1181: deterministic L4 extension before the CLCS cell lock."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import train_rqvae as T  # noqa: E402
import v63_export as E  # noqa: E402
import v63_target as VT  # noqa: E402

pytestmark = pytest.mark.skipif(
    not VT.PHASE1_TARGET.is_file() or not VT.PHASE1_SID.is_file()
    or not (VT.ROOT / "assets/behavior_graph_2018/forward.npz").is_file(),
    reason="host v63 graph/Phase-1 assets are not available",
)


def test_extend_collisions_is_deterministic_and_unique():
    raw3 = np.asarray([[1, 2, 3], [1, 2, 3], [4, 5, 6], [4, 5, 6], [4, 5, 6]], dtype=np.int64)
    a = E.extend_collisions(raw3, [256, 256, 256])
    b = E.extend_collisions(raw3, [256, 256, 256])
    assert np.array_equal(a, b)
    assert a.shape == (5, 4)
    assert len(np.unique(a, axis=0)) == len(a)
    assert np.array_equal(a[:, :3], raw3)


def test_real_collision_sample_survives_cell_lock():
    target = VT.V63Target()
    _, _, _, sid = VT.load_phase1()
    raw3 = np.asarray(sid[:, :3], dtype=np.int64)
    assert len(np.unique(raw3, axis=0)) < len(raw3)  # 9477/9922 on the host
    raw4 = E.extend_collisions(raw3, [256, 256, 256])
    out = E.build_item_sids(raw4, target, phase1_sid=sid)
    assert np.array_equal(out[:, :2], sid[:, :2])
    assert len(np.unique(out, axis=0)) == len(out)
    assert E.g1_check(sid, out)["pass"]
    # Same inputs -> same rows; L4 is assigned only within collision groups.
    out2 = E.build_item_sids(E.extend_collisions(raw3, [256, 256, 256]), target,
                             phase1_sid=sid)
    assert np.array_equal(out, out2)


def test_synthetic_5191_collision_groups_survive_cell_lock():
    """Real-scale 5,191/9,922 collision sample: L4 is assigned only per 3-code group."""
    n = 9922
    unique = 5191
    raw3 = np.empty((n, 3), dtype=np.int64)
    for item_id in range(n):
        value = item_id % unique
        raw3[item_id, 0] = (value >> 16) & 0xFF
        raw3[item_id, 1] = (value >> 8) & 0xFF
        raw3[item_id, 2] = value & 0xFF
    assert len(np.unique(raw3, axis=0)) == unique
    raw4 = E.extend_collisions(raw3, [256, 256, 256])
    assert len(np.unique(raw4, axis=0)) == n
    assert np.array_equal(raw4[:, :3], raw3)
    groups = {}
    for row, extended in zip(raw3.tolist(), raw4.tolist()):
        groups.setdefault(tuple(row), set()).add(int(extended[3]))
    counts = Counter(tuple(row) for row in raw3.tolist())
    assert all(len(values) == counts[key] for key, values in groups.items())

    arrays, _ = VT.build_target()
    target = SimpleNamespace(T0=arrays["T0"], T_kappa=arrays["T_kappa"],
                             phase_tokens=raw3[:, :2],
                             valid=np.ones(n, dtype=bool))
    locked = E.cell_locked_sid(raw4, target=target)
    assert np.array_equal(locked[:, :2], raw3[:, :2])
    assert len(np.unique(locked, axis=0)) == n
    assert E.g1_check(raw4, locked)["pass"]
    locked2 = E.cell_locked_sid(E.extend_collisions(raw3, [256, 256, 256]),
                                target=target)
    assert np.array_equal(locked, locked2)


def test_export_sid_three_column_path_extends_and_is_unique():
    target = VT.V63Target()
    _, _, _, sid = VT.load_phase1()
    raw3 = np.asarray(sid[:, :3], dtype=np.int64)
    exporter = object.__new__(E.ExportRQVAE)
    exporter.target = target
    out = exporter.export_sid(raw3)
    assert out.shape == (len(raw3), 4)
    assert len(np.unique(out, axis=0)) == len(out)
    assert np.array_equal(out[:, :2], sid[:, :2])
    assert E.g1_check(sid, out)["pass"]

def test_export_sid_three_column_entry_extends_and_is_unique():
    n = 9922
    unique = 5191
    raw3 = np.empty((n, 3), dtype=np.int64)
    for item_id in range(n):
        value = item_id % unique
        raw3[item_id, 0] = (value >> 16) & 0xFF
        raw3[item_id, 1] = (value >> 8) & 0xFF
        raw3[item_id, 2] = value & 0xFF
    arrays, _ = VT.build_target()
    target = SimpleNamespace(T0=arrays["T0"], T_kappa=arrays["T_kappa"],
                             phase_tokens=raw3[:, :2],
                             valid=np.ones(n, dtype=bool))
    adapter = object.__new__(E.ExportRQVAE)
    adapter.target = target
    out = adapter.export_sid(raw3, phase1_sid=raw3)
    assert out.shape == (n, 4)
    assert np.array_equal(out[:, :2], raw3[:, :2])
    assert len(np.unique(out, axis=0)) == n
    assert E.g1_check(E.extend_collisions(raw3), out)["pass"]
    assert np.array_equal(out, adapter.export_sid(raw3, phase1_sid=raw3))

def test_source_identity_is_fail_closed(monkeypatch, tmp_path):
    for name in ("GENREC_SOURCE_DIGEST", "GENREC_GIT_COMMIT", "GENREC_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError):
        T._require_source_identity()

    source = tmp_path / "src" / "train_rqvae.py"
    source.parent.mkdir(parents=True)
    source.write_text("", encoding="utf-8")
    workspace = tmp_path / "workspace.json"
    workspace.write_text('{"source_digest":"digest","git_commit":"%s","run_id":"run-1"}' % ("a" * 40), encoding="utf-8")
    monkeypatch.setattr(T, "__file__", str(source))
    monkeypatch.setenv("GENREC_SOURCE_DIGEST", "digest")
    monkeypatch.setenv("GENREC_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("GENREC_RUN_ID", "run-1")
    assert T._require_source_identity() == {"source_digest": "digest", "git_commit": "a" * 40, "run_id": "run-1"}
    monkeypatch.setenv("GENREC_SOURCE_DIGEST", "other")
    with pytest.raises(RuntimeError):
        T._require_source_identity()
