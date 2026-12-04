from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import isospec as IS  # noqa: E402


def test_isotropic_scale_preserves_distances_and_unit_rms():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(20, 6)) * np.asarray([3, 2, 1, 0.5, 0.25, 0.1])
    valid = np.ones(20, dtype=bool)
    coords, mu, sd, s_iso = IS.standardize_iso(raw, valid)
    assert np.allclose(sd, s_iso)
    assert abs(float(np.mean(coords ** 2)) - 1.0) < 1e-12
    assert abs(float(np.mean(np.var(coords, axis=0))) - 1.0) < 1e-12
    assert abs(float(np.mean(np.sum(coords ** 2, axis=1))) - raw.shape[1]) < 1e-10
    u, v = 2, 7
    ratio = np.linalg.norm(coords[u] - coords[v]) / np.linalg.norm(raw[u] - raw[v])
    assert abs(float(ratio) - 1.0 / s_iso) < 1e-12


def test_isotropic_differs_from_column_zscore():
    rng = np.random.default_rng(1)
    raw = rng.normal(size=(30, 4)) * np.asarray([5, 2, 1, 0.2])
    valid = np.ones(30, dtype=bool)
    iso, _, _, _ = IS.standardize_iso(raw, valid)
    z, _, _ = GC.standardize(raw, valid)
    assert iso.shape == z.shape
    assert not np.allclose(iso, z)
    assert np.var(iso[:, 0]) > np.var(iso[:, 1])
