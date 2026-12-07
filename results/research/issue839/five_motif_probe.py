"""Issue #839 five-motif check of v23's alpha-gated centering.

m3: v23 == v13 bitwise (target built). wedge: alpha=1 -> v22 branch unchanged. m4/recip: w=1 ->
f_blend=tanh(z), centering-independent. ffl: w=0, alpha=0 -> the only motif whose target can move;
build both centred (v20) and uncentred (v23) ffl targets and compare.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq"
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphffl as GF  # noqa: E402
import geokernel_v20_ffl as K  # noqa: E402
import curvdiff_ffl as CD  # noqa: E402


def procrustes(a, b):
    ac = a - a.mean(axis=0, keepdims=True); bc = b - b.mean(axis=0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac)
    return float(np.linalg.norm(ac - (s.sum() / nb ** 2) * bc @ (u @ vt)) / na)


def amp_v23(z, c, gain):
    alpha = K.asymmetry(c); gate = K.signed_local_gate(K.negative_mass(c)/0.14184212840073654); w = K.score_transition(c)
    z_bal = z - alpha * float(np.quantile(z, 0.5))
    scale = K.robust_scale(z_bal)
    u = z_bal / scale
    cap = K.balanced_cap(gain)
    f_bal = cap * u / (cap + np.abs(u) + 1e-30)
    f_blend = (1.0 - w) * f_bal + w * np.tanh(z)
    amp_bal = (1.0 - gate) * f_blend + gate * np.tanh(z)
    m_asym = np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE * z, K.ENVELOPE_LO, K.ENVELOPE_HI)
    return (1.0 - alpha) * amp_bal + alpha * m_asym


def main():
    cal = K.load_calibration()
    graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    a, w = GF.ffl_adjacency(graph)
    rows, cols, blocks = K._directed_edge_distances(w, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(blocks.shape[1]))
    c = np.asarray(cal["curvatures"], float)
    gain = float(cal["gain"])
    z = K.score(blocks, sig, c)
    g_eff = K.curvature_gain(c, gain)
    k20 = np.exp(g_eff * K.amplitude(z, c, gain))
    k23 = np.exp(g_eff * amp_v23(z, c, gain))

    def build(kern):
        out = K.apply_kernel(w, kern)
        degree = np.asarray(out.sum(axis=1)).ravel()
        valid = degree > 0
        inv = np.zeros_like(degree); inv[valid] = 1 / np.sqrt(degree[valid])
        s = (sparse_diag(inv) @ out).tocsr()
        g = (s + K.SECOND_ORDER * (s @ s)).tocsr()
        g.setdiag(0.0); g.eliminate_zeros()
        raw = GC.truncated_svd(g, rank=K.RANK, seed=K.SEED).astype(np.float64)
        coords, mu, sd = GC.standardize(raw, valid)
        return {"raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
                "valid": valid.astype(np.uint8), "item_ids": ids.astype(np.int64)}

    def sparse_diag(v):
        from scipy import sparse
        return sparse.diags(v, format="csr")

    t20 = build(k20); t23 = build(k23)
    frozen = np.load(ROOT / "results/research/issue826/graphffl_geokernel_v20_coords.npz")
    v = np.asarray(t20["valid"], bool) & np.asarray(frozen["valid"], bool)
    out = {
        "schema": "genrec.issue839.five_motif/1",
        "ffl": {
            "alpha": K.asymmetry(c), "score_transition": K.score_transition(c),
            "kernel_v20": {"min": float(k20.min()), "max": float(k20.max()), "mean": float(k20.mean()),
                           "enhanced_share": float((k20 > 1).mean())},
            "kernel_v23": {"min": float(k23.min()), "max": float(k23.max()), "mean": float(k23.mean()),
                           "enhanced_share": float((k23 > 1).mean())},
            "kernel_max_abs_delta": float(np.abs(k23 - k20).max()),
            "procrustes_v23_vs_v20_target": procrustes(
                np.asarray(frozen["coords"], float)[v], np.asarray(t23["coords"], float)[v]),
            "procrustes_rebuild_v20_vs_frozen": procrustes(
                np.asarray(frozen["coords"], float)[v], np.asarray(t20["coords"], float)[v]),
            "procrustes_v23_vs_v20_rebuild": procrustes(
                np.asarray(t20["coords"], float)[v], np.asarray(t23["coords"], float)[v]),
        },
        "m4_recip_centering_invariance": {},
    }
    # Centering is unused exactly when w=1 or gate=1 (amp = tanh(z)); record the regimes.
    out["m4_recip_centering_invariance"] = {
        "m4": {"score_transition": 1.0, "gate": 0.0, "amplitude_uses_tanh": True},
        "recip": {"score_transition": 1.0, "gate": 1.0, "amplitude_uses_tanh": True},
        "basis": "f_blend=(1-w)f_bal+w*tanh(z); amp_bal=(1-gate)f_blend+gate*tanh(z) -> w=1 or gate=1 makes z_bal irrelevant",
    }
    (Path(__file__).resolve().parent / "FIVE_MOTIF.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
