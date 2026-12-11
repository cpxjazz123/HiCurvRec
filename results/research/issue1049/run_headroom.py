"""Build catr_headroom.json over the five Phase 1 archived traces (read-only)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "results/research/issue1049"
PYTHON = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"

TRACES = {
    "m3": ("results/stage3_T5Train/TIGER_2018_graphm3_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_04-55-16",
           "results/research/issue572/motif_tri_curvdiff2_coords.npz"),
    "ffl": ("results/stage3_T5Train/TIGER_2018_graphffl_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_06-49-31",
            "results/research/issue600/motif_ffl_curvdiff_coords.npz"),
    "wedge": ("results/stage3_T5Train/TIGER_2018_graphwedge_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_01-57-11",
              "results/research/issue572/motif_wedge_curvdiff_coords.npz"),
    "m4": ("results/stage3_T5Train/TIGER_2018_graphm4_singlecard_calib_rq/logs/Amazon_2018_Instruments/Dec-10-2026_03-54-19",
           "results/research/issue553/motif_m4_curvdiff_coords.npz"),
    "recip": ("results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-53-27",
              "results/research/issue729/motif_recip_mixed_coords.npz"),
}

rows = {}
for motif, (trace, calibration) in TRACES.items():
    out = EVIDENCE / f"headroom_{motif}.json"
    cmd = [PYTHON, str(ROOT / f"stage2_RQ-VAE/TIGER_2018_graph{motif}_geokernel_u5_catr_rq/scripts/catr_headroom.py"),
           "--trace-dir", str(ROOT / trace), "--calibration", str(ROOT / calibration), "--output", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{motif}: {result.stderr}")
    rows[motif] = json.loads(out.read_text())
    print(motif, rows[motif]["top10_hits"], rows[motif]["status"])

payload = {"schema": "genrec.issue1049.headroom_all/1",
           "phase1_traces": {m: t for m, (t, _) in TRACES.items()},
           "calibrations": {m: c for m, (_, c) in TRACES.items()},
           "motifs": rows,
           "top20_candidates_retained": False,
           "conclusion": ("Phase 1 traces retain only the top-10 items and no candidate scores; "
                          "top-20 recall and rank 11-20 headroom are not computable without a new run. "
                          "No motif is second-segment ready."),
           "second_segment_ready": {m: False for m in rows}}
(EVIDENCE / "catr_headroom.json").write_text(json.dumps(payload, indent=2) + "\n")
print("written", EVIDENCE / "catr_headroom.json")
