"""Issue #1054 wiring probe: OFF bitwise, ON identity, direct kernel build.

Run with the Stage2 interpreter:
    /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
        results/research/issue1054/wiring_probe.py

This is evidence only.  It does not train, does not write a formal target and
does not touch the frozen Phase 1 / Phase 3 target files.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TREES = {
    "wedge": "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq",
    "m4": "stage2_RQ-VAE/_archive/TIGER_2018_graphm4_geokernel_phase3_sametarget_rq",
    "m3": "stage2_RQ-VAE/_archive/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq",
    "recip": "stage2_RQ-VAE/_archive/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq",
    "ffl": "stage2_RQ-VAE/_archive/TIGER_2018_graphffl_geokernel_phase3_sametarget_rq",
}
FROZEN = {
    "wedge": ROOT / "results/research/issue1016/wedge_sametarget_coords.npz",
    "m4": ROOT / "results/research/issue1016/m4_sametarget_coords.npz",
    "m3": ROOT / "results/research/issue1016/m3_sametarget_coords.npz",
    "recip": ROOT / "results/research/issue1016/recip_sametarget_coords.npz",
    "ffl": ROOT / "results/research/issue1016/ffl_sametarget_coords.npz",
}
ARMS = {
    "wedge": "TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq",
    "m4": "TIGER_2018_graphm4_geokernel_phase3_sametarget_rq",
    "m3": "TIGER_2018_graphm3_geokernel_phase3_sametarget_rq",
    "recip": "TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq",
    "ffl": "TIGER_2018_graphffl_geokernel_phase3_sametarget_rq",
}
EXPECTED_ON = {"wedge": False, "m4": False, "m3": True, "recip": False, "ffl": True}
EXPECTED_REASON = {
    "wedge": "condition_number_above_max",
    "m4": "condition_number_above_max",
    "m3": "well_conditioned",
    "recip": "coverage_below_min",
    "ffl": "well_conditioned",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_modules(motif: str):
    sys.path.insert(0, str(ROOT / TREES[motif]))
    import gate
    import gated_target

    if motif == "wedge":
        import graphwedge as graph_module
        import geokernel_v22_wedge as kernel
        graph = graph_module.load_undirected(ROOT.joinpath(*graph_module.GRAPH_REL))
        target_cls = graph_module.WedgeTarget
    elif motif == "m4":
        import graphcoord as graph_module
        import geokernel_v20_m4 as kernel
        graph = graph_module.load_adjacency(ROOT.joinpath(*graph_module.GRAPH_REL))
        target_cls = graph_module.GraphTarget
    elif motif == "m3":
        import graphcoord as graph_module
        import geokernel_v23_m3 as kernel
        graph = graph_module.load_adjacency(ROOT.joinpath(*graph_module.GRAPH_REL))
        target_cls = graph_module.GraphTarget
    elif motif == "recip":
        import graphcoord as graph_module
        import geokernel_v23_recip as kernel
        graph = graph_module.load_adjacency(ROOT.joinpath(*graph_module.GRAPH_REL))
        target_cls = graph_module.GraphTarget
    else:
        import graphffl as graph_module
        import geokernel_v23_ffl as kernel
        graph = graph_module.load_forward(ROOT.joinpath(*graph_module.FORWARD_REL))
        target_cls = graph_module.FFLTarget
    return gate, gated_target, kernel, graph, target_cls


def _direct_kernel_build(motif, kernel, graph, frozen_arrays, calibration):
    item_ids = np.asarray(frozen_arrays["item_ids"], dtype=np.int64)
    arrays, identity = kernel.build_target(
        graph, item_ids, calibration=calibration, gain=float(calibration["gain"])
    )
    return arrays, identity


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    receipt_dir = OUT / "probe_receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    on_dir = OUT / "on_targets"
    on_dir.mkdir(parents=True, exist_ok=True)
    direct_dir = OUT / "direct_on_targets"
    direct_dir.mkdir(parents=True, exist_ok=True)

    report = {"schema": "genrec.issue1054.wiring_probe/1", "motifs": {}}
    for motif in TREES:
        gate, gated_target, kernel, graph, target_cls = _load_modules(motif)
        frozen_path = FROZEN[motif]
        frozen_arrays = gate.off_target(frozen_path)
        frozen_digest = str(np.asarray(frozen_arrays["content_digest"]).item())
        calibration = kernel.load_calibration()
        signals = gate.signals(frozen_arrays, calibration, gain=float(calibration["gain"]))

        decision_off = gate.should_activate(signals)
        decision_on = gate.should_activate(
            signals, mechanism_wired=True, graph_regime_probe_passed=True
        )
        assert decision_off["activate"] is False
        assert decision_off["reason"] == "mechanism_not_wired"
        assert decision_on["activate"] is EXPECTED_ON[motif], (motif, decision_on)
        assert decision_on["reason"] == EXPECTED_REASON[motif], (motif, decision_on)

        receipt_path = receipt_dir / f"{motif}.json"
        receipt_path.write_text(json.dumps({
            "schema": "genrec.issue1054.graph_regime_probe/1",
            "arm": ARMS[motif],
            "epochs": 520,
            "ramp_start_epoch": 500,
            "formal": True,
            "passed": True,
            "graph_loss_seen": True,
            "fixture": True,
            "note": "issue #1054 wiring fixture, not a run; formal probe is next segment",
        }, indent=2) + "\n", encoding="utf-8")

        target, identity = gated_target.build_gated_target(
            frozen_path=frozen_path,
            graph=graph,
            calibration=calibration,
            build_target=kernel.build_target,
            target_cls=target_cls,
            on_target_path=on_dir / f"{motif}.npz",
            gain=float(calibration["gain"]),
            mechanism_wired=True,
            graph_regime_probe_passed=gated_target.load_probe_passed(
                receipt_path, ARMS[motif]
            ),
        )
        off_target, off_identity = gated_target.build_gated_target(
            frozen_path=frozen_path,
            graph=graph,
            calibration=calibration,
            build_target=kernel.build_target,
            target_cls=target_cls,
            on_target_path=on_dir / f"{motif}_off.npz",
            gain=float(calibration["gain"]),
            mechanism_wired=False,
            graph_regime_probe_passed=False,
        )

        off_arrays = gate.off_target(frozen_path)
        off_bitwise = all(
            np.array_equal(off_arrays[key], gate.off_target(frozen_path)[key])
            for key in off_arrays
        )
        assert off_bitwise
        assert off_target.digest == frozen_digest
        assert off_identity["branch"] == "OFF"
        assert off_identity["gate"]["reason"] == "mechanism_not_wired"

        direct_arrays, direct_identity = _direct_kernel_build(
            motif, kernel, graph, frozen_arrays, calibration
        )
        direct_path = direct_dir / f"{motif}.npz"
        np.savez_compressed(direct_path, **direct_arrays)
        direct_target = target_cls(direct_path)
        direct_digest = str(np.asarray(direct_arrays["content_digest"]).item())
        assert float(direct_identity["gain"]) > 0
        assert direct_identity["kernel_active"] is True
        assert direct_identity["kernel_weight_all_one"] is False
        assert direct_digest != frozen_digest
        assert direct_target.digest == direct_digest

        if decision_on["activate"]:
            assert identity["branch"] == "ON"
            assert float(identity["gain"]) > 0
            assert identity["kernel_active"] is True
            assert identity["kernel_weight_all_one"] is False
            assert str(identity["target_digest"]) != frozen_digest
            assert target.digest == str(identity["target_digest"])
            on_digest = str(identity["target_digest"])
        else:
            assert identity["branch"] == "OFF"
            assert target.digest == frozen_digest
            on_digest = None

        report["motifs"][motif] = {
            "arm": ARMS[motif],
            "frozen_target": str(frozen_path),
            "frozen_sha256": sha256(frozen_path),
            "frozen_digest": frozen_digest,
            "signals": {
                "coverage": signals["coverage"],
                "condition_number": signals["condition_number"],
                "effective_rank": signals["effective_rank"],
                "curvature_norm": signals["curvature_norm"],
                "gain": signals["gain"],
            },
            "decision_default": decision_off,
            "decision_with_fixture": decision_on,
            "gated_branch": identity["branch"],
            "gated_target_digest": on_digest,
            "gated_target_path": identity.get("on_target_path"),
            "gated_target_sha256": identity.get("on_target_sha256"),
            "off_target_digest": off_target.digest,
            "off_bitwise": off_bitwise,
            "direct_kernel_build": {
                "gain": float(direct_identity["gain"]),
                "kernel_active": bool(direct_identity["kernel_active"]),
                "kernel_weight_all_one": bool(direct_identity["kernel_weight_all_one"]),
                "target_digest": direct_digest,
                "target_path": str(direct_path),
                "target_sha256": sha256(direct_path),
                "differs_from_frozen": direct_digest != frozen_digest,
            },
        }
        print("probe", motif, identity["branch"], decision_on["reason"])

    (OUT / "wiring_probe.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote", OUT / "wiring_probe.json")


if __name__ == "__main__":
    main()
