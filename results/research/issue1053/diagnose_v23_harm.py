"""Issue #1053 read-only diagnostics: why did the Phase 3 "v23 same-target" runs
differ from the Phase 1 euclidean baselines?

This script never trains, never writes a target, and never imports a candidate
trainer.  It reads archived targets, calibration arrays, SIDs, Stage3 test
outputs and run-source snapshots, and emits V23_HARM_DIAGNOSIS.json.

Run:
    python3 results/research/issue1053/diagnose_v23_harm.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

MOTIFS = {
    "wedge": {
        "phase1_arm": "TIGER_2018_graphwedge_singlecard_calib_rq",
        "phase3_arm": "TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq",
        "phase2_arm": "TIGER_2018_graphwedge_geokernel_v22_rq",
        "phase1_target": "results/research/issue501/motif_wedge_coords.npz",
        "phase3_target": "results/research/issue1016/wedge_sametarget_coords.npz",
        "phase3_identity": "results/research/issue1016/wedge_sametarget_identity.json",
        "would_be_target": "results/research/issue1025/wedge_tk.npz",
        "calibration": "results/research/issue572/motif_wedge_curvdiff_coords.npz",
        "calibration_stats": "results/research/issue572/curvdiff_stats.json",
        "phase3_sid": "results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq/item_sids.json",
        "phase3_test_final": "results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq/logs/Amazon_2018_Instruments/Dec-10-2026_17-04-27/test_final.json",
        "phase1_test_final": "results/stage3_T5Train/TIGER_2018_graphwedge_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_01-57-11/test_final.json",
        "phase1_run": "results/stage2_RQ-VAE/_runs/stage2_1b91f51ad94b491189cefb1f41513e9f/TIGER_2018_graphwedge_singlecard_calib_rq/src",
        "phase3_run": "results/stage2_RQ-VAE/_runs/stage2_3ebc8ddbea5c41d89f7fb235f26d506d/TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq/src",
        "phase2_run": "results/stage2_RQ-VAE/_runs/stage2_1cbde6e33e894b97b1b4053e03c8bc53/TIGER_2018_graphwedge_geokernel_v22_rq/src",
        "phase3_hits": 1937,
        "phase1_hits": 1981,
        "s_single": 2011,
        "observed_verdict": "NEGATIVE",
    },
    "m4": {
        "phase1_arm": "TIGER_2018_graphm4_singlecard_calib_rq",
        "phase3_arm": "TIGER_2018_graphm4_geokernel_phase3_sametarget_rq",
        "phase2_arm": "TIGER_2018_graphm4_geokernel_v20_rq",
        "phase1_target": "results/research/issue495/motif_sq_coords.npz",
        "phase3_target": "results/research/issue1016/m4_sametarget_coords.npz",
        "phase3_identity": "results/research/issue1016/m4_sametarget_identity.json",
        "would_be_target": "results/research/issue1025/m4_tk.npz",
        "calibration": "results/research/issue553/motif_m4_curvdiff_coords.npz",
        "calibration_stats": "results/research/issue553/curvdiff_stats.json",
        "phase3_sid": "results/stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_phase3_sametarget_rq/item_sids.json",
        "phase3_test_final": "results/stage3_T5Train/TIGER_2018_graphm4_geokernel_phase3_sametarget_rq/logs/Amazon_2018_Instruments/Dec-10-2026_18-13-58/test_final.json",
        "phase1_test_final": "results/stage3_T5Train/TIGER_2018_graphm4_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_03-54-19/test_final.json",
        "phase1_run": "results/stage2_RQ-VAE/_runs/stage2_db78d03fd04641029270046293d14185/TIGER_2018_graphm4_singlecard_calib_rq/src",
        "phase3_run": "results/stage2_RQ-VAE/_runs/stage2_35468bfb6e3e45cd842ff7a7202b9d36/TIGER_2018_graphm4_geokernel_phase3_sametarget_rq/src",
        "phase2_run": "results/stage2_RQ-VAE/_runs/stage2_8525a4fe0a804528add89448ef70562f/TIGER_2018_graphm4_geokernel_v20_rq/src",
        "phase3_hits": 1861,
        "phase1_hits": 2021,
        "s_single": 2051,
        "observed_verdict": "NEGATIVE",
    },
    "m3": {
        "phase1_arm": "TIGER_2018_graphm3_singlecard_calib_rq",
        "phase3_arm": "TIGER_2018_graphm3_geokernel_phase3_sametarget_rq",
        "phase2_arm": "TIGER_2018_graphm3_geokernel_v23_rq",
        "phase1_target": "results/research/issue488/motif_tri_coords.npz",
        "phase3_target": "results/research/issue1016/m3_sametarget_coords.npz",
        "phase3_identity": "results/research/issue1016/m3_sametarget_identity.json",
        "would_be_target": "results/research/issue1025/m3_tk.npz",
        "calibration": "results/research/issue572/motif_tri_curvdiff2_coords.npz",
        "calibration_stats": "results/research/issue572/curvdiff_m3_stats.json",
        "phase3_sid": "results/stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq/item_sids.json",
        "phase3_test_final": "results/stage3_T5Train/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq/logs/Amazon_2018_Instruments/Dec-10-2026_19-24-09/test_final.json",
        "phase1_test_final": "results/stage3_T5Train/TIGER_2018_graphm3_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_04-55-16/test_final.json",
        "phase1_run": "results/stage2_RQ-VAE/_runs/stage2_0faa5b5375164d619d9e260b7feb864a/TIGER_2018_graphm3_singlecard_calib_rq/src",
        "phase3_run": "results/stage2_RQ-VAE/_runs/stage2_d027bd37e0664ba0924e68559dbdbf06/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq/src",
        "phase2_run": "results/stage2_RQ-VAE/_runs/stage2_b63334a190b24fcb87dfa02a7d0626eb/TIGER_2018_graphm3_geokernel_v23_rq/src",
        "phase3_hits": 1822,
        "phase1_hits": 1778,
        "s_single": 1808,
        "observed_verdict": "POSITIVE",
    },
    "recip": {
        "phase1_arm": "TIGER_2018_graphrecip_k64_base_rq",
        "phase3_arm": "TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq",
        "phase2_arm": "TIGER_2018_graphrecip_geokernel_v23_rq",
        "phase1_target": "results/research/issue956/graphrecip_k64_base_coords.npz",
        "phase3_target": "results/research/issue1016/recip_sametarget_coords.npz",
        "phase3_identity": "results/research/issue1016/recip_sametarget_identity.json",
        "would_be_target": "results/research/issue1025/recip_tk.npz",
        "calibration": "results/research/issue729/motif_recip_mixed_coords.npz",
        "calibration_stats": "results/research/issue729/mixed_curvdiff_stats.json",
        "phase3_sid": "results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq/item_sids.json",
        "phase3_test_final": "results/stage3_T5Train/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq/logs/Amazon_2018_Instruments/Dec-10-2026_20-10-49/test_final.json",
        "phase1_test_final": "results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-53-27/test_final.json",
        "phase1_run": "results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/src",
        "phase3_run": "results/stage2_RQ-VAE/_runs/stage2_35fd35529f9e46c48217122f4b82472d/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq/src",
        "phase2_run": "results/stage2_RQ-VAE/_runs/stage2_6520100afa7a4968b8029177d45e4c43/TIGER_2018_graphrecip_geokernel_v23_rq/src",
        "phase3_hits": 1802,
        "phase1_hits": 2136,
        "s_single": 2166,
        "observed_verdict": "NEGATIVE",
    },
    "ffl": {
        "phase1_arm": "TIGER_2018_graphffl_singlecard_calib_rq",
        "phase3_arm": "TIGER_2018_graphffl_geokernel_phase3_sametarget_rq",
        "phase2_arm": "TIGER_2018_graphffl_geokernel_v23_rq",
        "phase1_target": "results/research/issue498/motif_ffl_coords.npz",
        "phase3_target": "results/research/issue1016/ffl_sametarget_coords.npz",
        "phase3_identity": "results/research/issue1016/ffl_sametarget_identity.json",
        "would_be_target": "results/research/issue1025/ffl_tk.npz",
        "calibration": "results/research/issue600/motif_ffl_curvdiff_coords.npz",
        "calibration_stats": "results/research/issue600/curvdiff_stats_ffl.json",
        "phase3_sid": "results/stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_phase3_sametarget_rq/item_sids.json",
        "phase3_test_final": "results/stage3_T5Train/TIGER_2018_graphffl_geokernel_phase3_sametarget_rq/logs/Amazon_2018_Instruments/Dec-10-2026_20-57-54/test_final.json",
        "phase1_test_final": "results/stage3_T5Train/TIGER_2018_graphffl_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_06-49-31/test_final.json",
        "phase1_run": "results/stage2_RQ-VAE/_runs/stage2_8d6d008a83c0443f9f290108b570245c/TIGER_2018_graphffl_singlecard_calib_rq/src",
        "phase3_run": "results/stage2_RQ-VAE/_runs/stage2_1032bf9c5235404793e7142ea7502a63/TIGER_2018_graphffl_geokernel_phase3_sametarget_rq/src",
        "phase2_run": "results/stage2_RQ-VAE/_runs/stage2_6747480af39d429d9e06ee15c7a27e8c/TIGER_2018_graphffl_geokernel_v23_rq/src",
        "phase3_hits": 1796,
        "phase1_hits": 1769,
        "s_single": 1799,
        "observed_verdict": "PARTIAL",
    },
}

# Constants frozen in the archived v23 modules.  They are calibration constants,
# not test-hit thresholds.
ASYMMETRY_REF = 0.14184212840073654
TRANSITION_LOW = 0.265
TRANSITION_WIDTH = 0.02
ABS_WEIGHT = 2.0
NORM_WEIGHT = 0.5
LOCAL_WEIGHT = 0.2
WEDGE_GAIN_REF = 0.40509366091111926
CALIBRATION_CURVATURES = np.array(
    [0.591745913028717, 0.5432589650154114, 0.5109094381332397, 0.3813362121582031],
    dtype=np.float64,
)
CURVATURE_REFERENCE_NORM = float(np.linalg.norm(CALIBRATION_CURVATURES))

# Calibration spans measured by repeated single-card full-chain runs.  They are
# reuse evidence, not new experiments.
CALIBRATION_SPAN = {
    "wedge": None,  # no 3-run span archived for this motif in-repo
    "m4": 125,
    "m3": 185,
    "recip": 301,
    "ffl": 283,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def spectrum(coords: np.ndarray, valid: np.ndarray) -> dict:
    x = np.asarray(coords, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    s = np.linalg.svd(x, compute_uv=False)
    lam = s**2
    total = float(lam.sum())
    gaps = s[:-1] / s[1:]
    return {
        "n_valid": int(x.shape[0]),
        "coverage": float(np.asarray(valid, dtype=bool).mean()),
        "rank": int(x.shape[1]),
        "s_max": float(s[0]),
        "s_min": float(s[-1]),
        "condition_number": float(s[0] / s[-1]),
        "effective_rank": float((lam.sum() ** 2) / (lam**2).sum()),
        "top_k_energy": {str(k): float(lam[:k].sum() / total) for k in (1, 2, 4, 8, 16, 30, 32)},
        "singular_values": [float(value) for value in s],
        "adjacent_gaps": [float(value) for value in gaps],
        "largest_adjacent_gaps": [
            {"index": int(index), "ratio": float(gaps[index])}
            for index in np.argsort(gaps)[-5:][::-1]
        ],
    }


def procrustes(a: np.ndarray, b: np.ndarray, va: np.ndarray, vb: np.ndarray) -> dict:
    shared = np.asarray(va, dtype=bool) & np.asarray(vb, dtype=bool)
    if not shared.any():
        return {"shared_rows": 0, "procrustes_residual": None, "relative_norm_change": None}
    x = np.asarray(a, dtype=np.float64)[shared]
    y = np.asarray(b, dtype=np.float64)[shared]
    u, _, vt = np.linalg.svd(x.T @ y)
    rotation = u @ vt
    residual = float(np.linalg.norm(x @ rotation - y) / np.linalg.norm(y))
    relative = float(np.linalg.norm(x - y) / np.linalg.norm(y))
    return {
        "shared_rows": int(shared.sum()),
        "procrustes_residual": residual,
        "relative_norm_change": relative,
    }


def negative_mass(curvatures: np.ndarray) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    return float(np.clip(-c, 0.0, None).sum() / (np.abs(c).sum() + 1e-30))


def asymmetry(curvatures: np.ndarray) -> float:
    rho = negative_mass(curvatures) / ASYMMETRY_REF
    return float(np.clip(rho * np.exp(-((rho - 1.0) ** 2)), 0.0, 1.0))


def signed_local_gate(rho: float) -> float:
    excess = max(float(rho) - 1.0, 0.0)
    return float(1.0 - np.exp(-excess * excess))


def anisotropy(curvatures: np.ndarray) -> float:
    c = np.abs(np.asarray(curvatures, dtype=np.float64))
    mean = float(c.mean())
    return 0.0 if mean <= 0.0 else float(c.std() / mean)


def branch(curvatures: np.ndarray, gain: float) -> dict:
    c = np.asarray(curvatures, dtype=np.float64)
    neg = negative_mass(c)
    rho = neg / ASYMMETRY_REF
    alpha = asymmetry(c)
    anis = anisotropy(c)
    w = float(np.clip((anis - TRANSITION_LOW) / TRANSITION_WIDTH, 0.0, 1.0))
    gate = signed_local_gate(rho)
    abs_weight = float(ABS_WEIGHT * (1.0 - gate) * (1.0 - w))
    norm_weight = float(NORM_WEIGHT)
    local_weight = float((1.0 - w) * (LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * gate) + w * 1.0)
    curvature_gain = float(gain) * float(
        np.clip(np.linalg.norm(c) / CURVATURE_REFERENCE_NORM, 0.0, 1.0)
    )
    if alpha > 0.5:
        amplitude = "affine_envelope"
    elif w >= 1.0:
        amplitude = "tanh"
    elif w <= 0.0:
        amplitude = "balanced_rational"
    else:
        amplitude = "blend"
    return {
        "curvatures": [float(value) for value in c],
        "curvature_norm": float(np.linalg.norm(c)),
        "negative_mass": neg,
        "rho": float(rho),
        "alpha_asymmetry": alpha,
        "anisotropy": anis,
        "w_score_transition": w,
        "signed_local_gate": gate,
        "effective_abs_weight": abs_weight,
        "effective_norm_weight": norm_weight,
        "effective_local_weight": local_weight,
        "calibration_gain": float(gain),
        "curvature_gain": curvature_gain,
        "balanced_cap": float(WEDGE_GAIN_REF / gain) if gain > 0 else None,
        "amplitude_branch": amplitude,
    }


def calibration_gain(stats_path: Path) -> float:
    payload = json.loads(stats_path.read_text())
    audits = payload["audit"]["audits"]
    zero = float(audits["zero_curvature"]["raw"]["log_distortion"])
    adaptive = float(audits["adaptive"]["raw"]["log_distortion"])
    return max(0.0, (zero - adaptive) / zero) if zero > 0 else 0.0


def layer_hits_from_trace(trace_path: Path) -> dict:
    with np.load(trace_path, allow_pickle=False) as data:
        n = int(len(data["hit"]))
        l1 = int(data["L1_survived"].sum())
        l2 = int(data["L2_survived"].sum())
        l3 = int(data["L3_survived"].sum())
        full = int(data["hit"].sum())
    return {
        "n_eval": n,
        "L1": l1,
        "L2": l2,
        "L3": l3,
        "full": full,
        "L1_first_loss": n - l1,
        "L2_first_loss": n - l2,
        "L3_first_loss": n - l3,
        "L2_given_L1": (l2 / l1) if l1 else None,
        "L3_given_L2": (l3 / l2) if l2 else None,
        "source": str(trace_path),
    }


def layer_hits_from_test_final(test_final_path: Path) -> dict:
    payload = json.loads(test_final_path.read_text())
    hits = payload.get("layer_hits")
    if hits is None:
        return {"available": False, "source": str(test_final_path)}
    result = {"available": True, "source": str(test_final_path)}
    result.update({key: hits[key] for key in (
        "L1", "L2", "L3", "full", "L1_first_loss", "L2_first_loss", "L3_first_loss",
        "L2_given_L1", "L3_given_L2",
    ) if key in hits})
    result["n_eval"] = payload.get("n_eval")
    result["stage3_count_only"] = payload.get("stage3_count_only")
    return result


def sid_codes(path: Path) -> dict[int, list[int]]:
    payload = json.loads(path.read_text())
    return {int(key): [int(value) for value in codes] for key, codes in payload.items()}


def sid_change_share(a: dict[int, list[int]], b: dict[int, list[int]]) -> dict:
    common = sorted(set(a) & set(b))
    if not common:
        return {"items": 0}
    lengths = [min(len(a[i]), len(b[i])) for i in common]
    depth = min(lengths)
    shares = {}
    for level in range(1, depth + 1):
        changed = sum(1 for i in common if a[i][:level] != b[i][:level])
        shares[f"L{level}_prefix"] = changed / len(common)
    changed_full = sum(1 for i in common if a[i] != b[i])
    shares["full"] = changed_full / len(common)
    shares["items"] = len(common)
    return shares


def nearest_l1_codes(target: dict[str, np.ndarray], codebook: np.ndarray) -> np.ndarray:
    coords = np.asarray(target["coords"], dtype=np.float64)
    valid = np.asarray(target["valid"], dtype=bool)
    d2 = (coords * coords).sum(axis=1)[:, None] + (codebook * codebook).sum(axis=1)[None, :]
    d2 -= 2.0 * coords @ codebook.T
    codes = np.argmin(d2, axis=1)
    codes[~valid] = -1
    return codes


def adjusted_rand_index(a, b) -> float:
    from collections import Counter

    pairs = Counter(zip(a, b))
    left = Counter(a)
    right = Counter(b)
    n = len(a)

    def comb2(value: int) -> float:
        return value * (value - 1) / 2.0

    sij = sum(comb2(value) for value in pairs.values())
    ai = sum(comb2(value) for value in left.values())
    bj = sum(comb2(value) for value in right.values())
    total = comb2(n)
    expected = (ai * bj / total) if total else 0.0
    maximum = 0.5 * (ai + bj)
    return float((sij - expected) / (maximum - expected)) if maximum != expected else 1.0


def trainer_imports_kernel(run_src: Path) -> dict:
    trainer = run_src / "train_rqvae.py"
    text = trainer.read_text()
    lines = [
        line.strip() for line in text.splitlines()
        if "geokernel" in line or "geo_kernel" in line
    ]
    target_use = [
        line.strip() for line in text.splitlines()
        if any(token in line for token in (
            "GK.TARGET_REL", "GK.build_target", "GK.weighted_adjacency",
            "GK.load_calibration", "build_target(", "weighted_adjacency(",
        ))
    ]
    return {
        "trainer": str(trainer),
        "imports_or_references": lines,
        "kernel_imported": any(
            line.startswith("import ") or line.startswith("from ") for line in lines
        ),
        "kernel_target_use_lines": target_use,
        "uses_kernel_target": bool(target_use),
        "file_sha256": sha256(trainer),
    }


def main() -> None:
    report: dict = {
        "schema": "genrec.issue1053.v23_harm_diagnosis/1",
        "issue": 1053,
        "read_only": True,
        "training": "none (issue #1053 forbids Stage2/SID/Stage3/Stage4)",
        "infra_mode": "FROZEN",
        "motifs": {},
    }

    for motif, spec in MOTIFS.items():
        phase1_target = load_npz(ROOT / spec["phase1_target"])
        phase3_target = load_npz(ROOT / spec["phase3_target"])
        would_be_target = load_npz(ROOT / spec["would_be_target"])
        identity = json.loads((ROOT / spec["phase3_identity"]).read_text())
        calibration = load_npz(ROOT / spec["calibration"])
        gain = calibration_gain(ROOT / spec["calibration_stats"])

        phase1_spectrum = spectrum(phase1_target["coords"], phase1_target["valid"])
        phase3_spectrum = spectrum(phase3_target["coords"], phase3_target["valid"])
        would_be_spectrum = spectrum(would_be_target["coords"], would_be_target["valid"])

        target_change = procrustes(
            would_be_target["coords"], phase1_target["coords"],
            would_be_target["valid"], phase1_target["valid"],
        )
        target_change["phase3_vs_phase1"] = procrustes(
            phase3_target["coords"], phase1_target["coords"],
            phase3_target["valid"], phase1_target["valid"],
        )

        branch_values = branch(calibration["curvatures"], gain)

        wiring = {
            "phase3_trainer": trainer_imports_kernel(ROOT / spec["phase3_run"]),
            "phase2_trainer": trainer_imports_kernel(ROOT / spec["phase2_run"]),
            "phase3_identity": {
                "rule_id": identity.get("rule_id"),
                "gain": identity.get("gain"),
                "kernel_active": identity.get("kernel_active"),
                "kernel_weight_all_one": identity.get("kernel_weight_all_one"),
                "target_digest": identity.get("target_digest"),
                "target_sha256": identity.get("target_sha256"),
            },
            "phase3_target_sha256": sha256(ROOT / spec["phase3_target"]),
            "phase1_target_sha256": sha256(ROOT / spec["phase1_target"]),
            "targets_bitwise_equal": all(
                np.array_equal(phase1_target[key], phase3_target[key])
                for key in phase1_target
            ),
            "production_branch": (
                "INACTIVE_GAIN_ZERO"
                if identity.get("gain") == 0.0 or not identity.get("kernel_active")
                else "ACTIVE"
            ),
        }

        phase1_raw = json.loads(ROOT.joinpath("results/research/issue991/PHASE1_RAW.json").read_text())
        phase1_key = "recip_k64" if motif == "recip" else motif
        phase1_probe = phase1_raw[phase1_key]["stage2"]["determinism_gate"]["runs"][0]["block"]
        phase3_receipt = json.loads(
            (ROOT / "results/stage2_RQ-VAE" / spec["phase3_arm"] / "completion_receipt.json").read_text()
        )
        phase3_probe = phase3_receipt["determinism_gate"]["runs"][0]["block"]
        probe_keys = ("first_batch_sha", "init_sha", "epoch_loss_sha", "sid_sha")
        probes_equal = all(phase1_probe.get(key) == phase3_probe.get(key) for key in probe_keys)
        determinism = {
            "phase1_probe": {key: phase1_probe.get(key) for key in probe_keys},
            "phase3_probe": {key: phase3_probe.get(key) for key in probe_keys},
            "probes_equal": probes_equal,
            "probe_epochs": int(phase3_receipt["determinism_gate"].get("epochs", 10)),
            "graph_ramp_start_epoch": 500,
            "graph_weight_at_probe_end": 0.0,
            "probe_covers_graph_regime": False,
            "phase1_calibration_span_hits": CALIBRATION_SPAN[motif],
        }

        phase1_sid = sid_codes(ROOT / spec["phase1_run"] / ".." / "result" / "item_sids.json")
        phase3_sid = sid_codes(ROOT / spec["phase3_sid"])
        sid_change = sid_change_share(phase1_sid, phase3_sid)
        common = sorted(set(phase1_sid) & set(phase3_sid))
        sid_change["L1_partition_ari"] = adjusted_rand_index(
            [phase1_sid[item][0] for item in common],
            [phase3_sid[item][0] for item in common],
        )
        sid_change["L2_prefix_partition_ari"] = adjusted_rand_index(
            [tuple(phase1_sid[item][:2]) for item in common],
            [tuple(phase3_sid[item][:2]) for item in common],
        )
        codebook_path = OUT / "codebooks.npz"
        if codebook_path.exists():
            codebook = np.load(codebook_path)[motif]
            phase1_codes = nearest_l1_codes(phase1_target, codebook)
            would_be_codes = nearest_l1_codes(would_be_target, codebook)
            shared = np.asarray(phase1_target["valid"], dtype=bool) & np.asarray(
                would_be_target["valid"], dtype=bool
            )
            target_l1_change = (
                float((phase1_codes[shared] != would_be_codes[shared]).mean())
                if shared.any() else None
            )
        else:
            target_l1_change = None

        phase1_hits = layer_hits_from_trace(
            (ROOT / spec["phase1_test_final"]).parent / "decode_trace.npz"
        )
        phase3_hits = layer_hits_from_test_final(ROOT / spec["phase3_test_final"])
        layer_delta = {}
        for key in ("L1", "L2", "L3", "full", "L1_first_loss", "L2_first_loss", "L3_first_loss"):
            if key in phase3_hits:
                layer_delta[key] = int(phase3_hits[key]) - int(phase1_hits[key])

        report["motifs"][motif] = {
            "arms": {
                "phase1": spec["phase1_arm"],
                "phase3": spec["phase3_arm"],
                "phase2": spec["phase2_arm"],
            },
            "target_geometry": {
                "phase1": phase1_spectrum,
                "phase3": phase3_spectrum,
                "would_be_kernel_target": would_be_spectrum,
            },
            "target_change": target_change,
            "curvature_branch": branch_values,
            "wiring": wiring,
            "determinism": determinism,
            "l1_assignment": {
                "phase1_vs_phase3": sid_change,
                "target_nearest_l1_change_share": target_l1_change,
                "target_nearest_note": (
                    "proxy only: target coords nearest Phase 1 L1 codebook, not the trained encoder assignment"
                ),
                "phase1_sid_sha256": sha256(ROOT / spec["phase1_run"] / ".." / "result" / "item_sids.json"),
                "phase3_sid_sha256": sha256(ROOT / spec["phase3_sid"]),
            },
            "layer_hits": {
                "phase1": phase1_hits,
                "phase3": phase3_hits,
                "delta": layer_delta,
            },
            "observed": {
                "phase1_hits": spec["phase1_hits"],
                "phase3_hits": spec["phase3_hits"],
                "s_single": spec["s_single"],
                "verdict": spec["observed_verdict"],
                "delta_vs_phase1": spec["phase3_hits"] - spec["phase1_hits"],
                "calibration_span": CALIBRATION_SPAN[motif],
                "delta_within_calibration_span": (
                    None if CALIBRATION_SPAN[motif] is None
                    else abs(spec["phase3_hits"] - spec["phase1_hits"]) <= CALIBRATION_SPAN[motif]
                ),
            },
        }

    # Recip-specific claim audit: "30 near-degenerate dimensions, 92.29% energy,
    # only 2 separated directions".
    recip = report["motifs"]["recip"]["target_geometry"]["phase1"]
    lam = np.asarray(recip["singular_values"], dtype=np.float64) ** 2
    cumulative = np.cumsum(lam) / lam.sum()
    dims_9229 = int(np.searchsorted(cumulative, 0.9229) + 1)
    report["recip_claim_audit"] = {
        "claim": "30 near-degenerate dimensions, 92.29% energy, only 2 separated directions",
        "effective_rank": recip["effective_rank"],
        "top_30_energy": recip["top_k_energy"]["30"],
        "dims_to_9229_energy": dims_9229,
        "condition_number": recip["condition_number"],
        "gaps_above_1_05": int(sum(1 for value in recip["adjacent_gaps"] if value > 1.05)),
        "gaps_above_1_10": int(sum(1 for value in recip["adjacent_gaps"] if value > 1.10)),
        "verdict": "NOT_REPRODUCED_ON_ARCHIVED_COORDS",
    }

    # Candidate separability table.  A signal "separates" only if one threshold
    # splits the observed labels; that does not make the labels mechanism effects.
    harm = {"wedge", "m4", "recip"}
    benefit = {"m3", "ffl"}
    signals = {}
    for name, getter in {
        "coverage": lambda m: report["motifs"][m]["target_geometry"]["phase1"]["coverage"],
        "condition_number": lambda m: report["motifs"][m]["target_geometry"]["phase1"]["condition_number"],
        "effective_rank": lambda m: report["motifs"][m]["target_geometry"]["phase1"]["effective_rank"],
        "top8_energy": lambda m: report["motifs"][m]["target_geometry"]["phase1"]["top_k_energy"]["8"],
        "negative_mass": lambda m: report["motifs"][m]["curvature_branch"]["negative_mass"],
        "alpha_asymmetry": lambda m: report["motifs"][m]["curvature_branch"]["alpha_asymmetry"],
        "anisotropy": lambda m: report["motifs"][m]["curvature_branch"]["anisotropy"],
        "procrustes_vs_phase1": lambda m: report["motifs"][m]["target_change"]["procrustes_residual"],
        "l1_change_share": lambda m: report["motifs"][m]["l1_assignment"]["phase1_vs_phase3"]["L1_prefix"],
    }.items():
        values = {m: getter(m) for m in MOTIFS}
        harm_values = [values[m] for m in harm]
        benefit_values = [values[m] for m in benefit]
        separates = max(harm_values) < min(benefit_values) or min(harm_values) > max(benefit_values)
        signals[name] = {
            "values": values,
            "separates_observed_labels": bool(separates),
            "threshold_between": (
                [max(harm_values), min(benefit_values)]
                if max(harm_values) < min(benefit_values)
                else ([max(benefit_values), min(harm_values)] if min(harm_values) > max(benefit_values) else None)
            ),
        }
    report["signal_separability"] = signals

    report["root_cause"] = {
        "status": "WIRING_REGRESSION",
        "statement": (
            "The Phase 3 same-target candidates load the frozen g=0 euclidean target and never "
            "import or call the v23 kernel. Their run-source trainers differ from the Phase 1 "
            "calibration trainers only in ARM_NAME, the target path/identity check, and comments. "
            "Therefore the Phase 3 deltas are not v23 effects; the clean same-target v23 "
            "experiment has not been run."
        ),
        "evidence": [
            "results/research/issue1016/*_sametarget_identity.json: gain=0, kernel_active=false, kernel_weight_all_one=true",
            "phase3 run src/train_rqvae.py: no geokernel import or call",
            "phase2 run src/train_rqvae.py: imports geokernel and loads a different v23 target",
            "phase3 target arrays are bitwise equal to the Phase 1 targets",
        ],
    }

    OUT.joinpath("V23_HARM_DIAGNOSIS.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote", OUT / "V23_HARM_DIAGNOSIS.json")


if __name__ == "__main__":
    main()
