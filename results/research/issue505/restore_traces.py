"""Restore the reference decode traces that the local cleanup removed.

The traces are the archived six-piece `decode_trace.npz` objects; this script
copies them back from R2 and verifies each sha256 against `r2_ledger.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(ROOT / "results/research/issue139"))
from r2_layout import BUCKET, rclone, sha256  # noqa: E402

REFS = {
    "119": "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44",
    "123": "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
    "163": "results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-53-24",
    "197": "results/stage3_T5Train/TIGER_2018_graphm3_rq/logs/Amazon_2018_Instruments/Dec-02-2026_19-35-59",
    "201": "results/stage3_T5Train/TIGER_2018_graphm4_rq/logs/Amazon_2018_Instruments/Dec-02-2026_20-55-21",
    "203": "results/stage3_T5Train/TIGER_2018_graphm34_rq/logs/Amazon_2018_Instruments/Dec-02-2026_21-22-27",
    "205": "results/stage3_T5Train/TIGER_2018_graphffl_rq/logs/Amazon_2018_Instruments/Dec-02-2026_21-47-21",
    "206": "results/stage3_T5Train/TIGER_2018_graphrecip_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-11-59",
    "208": "results/stage3_T5Train/TIGER_2018_graphwedge_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-41-45",
    "210": "results/stage3_T5Train/TIGER_2018_graphm3w_rq/logs/Amazon_2018_Instruments/Dec-02-2026_23-09-30",
}


def main() -> None:
    ledger = json.loads((ROOT / "results/research/issue139/r2_ledger.json").read_text())
    for number, rel in REFS.items():
        dest = ROOT / rel
        target = dest / "decode_trace.npz"
        expected = ledger[number]["files"]["decode_trace.npz"]
        if target.is_file() and sha256(target) == expected:
            print("present", number, rel)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        result = rclone(["copy", "%s/%s/decode_trace.npz" % (BUCKET, number), str(dest)])
        if result.returncode != 0:
            raise SystemExit("rclone failed for %s: %s" % (number, result.stderr[-400:]))
        actual = sha256(target)
        if actual != expected:
            raise SystemExit("sha mismatch for %s: %s != %s" % (number, actual, expected))
        print("restored", number, rel)


if __name__ == "__main__":
    main()
