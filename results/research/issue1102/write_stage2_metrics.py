from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/stage2_RQ-VAE/_runs/stage2_f69fc37c970947efb1c748681f2c5b36/TIGER_2018_graphrecip_v40_l1cap_rq/result"
SID = RUN / "item_sids.json"
sys.path.insert(0, str(ROOT / "results/research/issue1101"))
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v40_l1cap_rq"))
import stage2_layers as S
import l1_guard_capacity as G
payload = json.loads(SID.read_text())
ids = sorted(payload, key=int)
tokens = np.asarray([payload[k][:3] for k in ids], dtype=np.int64)
summary = json.loads((RUN / "graphcoord_summary.json").read_text())
sha = hashlib.sha256(SID.read_bytes()).hexdigest()
record = S.build_record(tokens, summary, str(SID), sha, 512, "stage2_f69fc37c970947efb1c748681f2c5b36")
out = ROOT / "results/stage2_RQ-VAE/TIGER_2018_graphrecip_v40_l1cap_rq/stage2_metrics" / (sha + ".json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(record, indent=2) + "\n")
verdict = G.classify_file(out)
print(json.dumps({"record": str(out), "l1_codebook_size": record["l1_codebook_size"],
                  "l1_unique": record["l1_unique"], "l1_collision": record["l1_collision"],
                  "guard": verdict}, indent=2))
