"""Compare COUNT_ONLY layer hits with the archived decode_trace from the same run."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
TRACE = (ROOT.parents[2] / "results/stage3_T5Train/TIGER_2018_base_rq_singlecard_calib_rq/logs/"
         "Amazon_2018_Instruments/Dec-09-2026_17-33-51/decode_trace.npz")
run = json.loads((ROOT / "count_only" / "run.json").read_text())
with np.load(TRACE) as z:
    expected = {
        "L1": int(z["L1_survived"].sum()),
        "L2": int(z["L2_survived"].sum()),
        "L3": int(z["L3_survived"].sum()),
        "full": int(z["hit"].sum()),
    }
    n = int(len(z["hit"]))
reported = run["layer_hits"]
compare = {k: reported.get(k) == expected[k] for k in ("L1", "L2", "L3", "full")}
payload = {"schema": "genrec.issue990.cross_check/1", "trace": str(TRACE),
           "n_trace_rows": n, "expected": expected,
           "reported": {k: reported.get(k) for k in ("L1", "L2", "L3", "full")},
           "compare": compare, "all_equal": all(compare.values())}
(ROOT / "CROSS_CHECK.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
