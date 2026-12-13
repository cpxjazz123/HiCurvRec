from __future__ import annotations
import hashlib, json
from collections import Counter
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_6090b8f8cc6c47e39ba20f3d31df51e7/TIGER_2018_graphrecip_v58_formanorth_rq"
ARM = "TIGER_2018_graphrecip_v58_formanorth_rq"
sid = (RUN / "result/item_sids.json").resolve()
payload = json.loads(sid.read_text())
sha = hashlib.sha256(sid.read_bytes()).hexdigest()
rows = [tuple(v[:3]) for v in payload.values()]
items = len(rows)
levels = []
for level in (1, 2, 3):
    keys = [r[:level] for r in rows]
    counts = Counter(keys)
    unique = len(counts)
    levels.append({"level": level, "unique": unique,
                   "collision": 1.0 - unique / items,
                   "max_bucket": max(counts.values())})
trigrams = len({r[:3] for r in rows})
record = {
    "schema": "genrec.issue1101.stage2_layers/1",
    "arm": ARM,
    "run_id": "stage2_6090b8f8cc6c47e39ba20f3d31df51e7",
    "sid": {"path": str(sid), "sha256": sha},
    "items": items,
    "l1_codebook_size": 256,
    "l1_unique": levels[0]["unique"],
    "l1_collision": levels[0]["collision"],
    "l1_distinct": levels[0]["unique"],
    "distinct_l2_prefixes": levels[1]["unique"],
    "distinct_trigrams": trigrams,
    "l3_collision": levels[2]["collision"],
    "levels": levels,
    "occupancy": {"l1_unique": levels[0]["unique"], "l1_max_bucket": levels[0]["max_bucket"],
                  "l2_unique": levels[1]["unique"], "l2_max_bucket": levels[1]["max_bucket"],
                  "l3_unique": levels[2]["unique"], "l3_max_bucket": levels[2]["max_bucket"]},
}
out = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (sha + ".json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({"record": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                  "sid_sha256": sha, "collision": levels[2]["collision"],
                  "levels": levels}, indent=2))
