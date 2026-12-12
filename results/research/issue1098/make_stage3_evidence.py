"""Issue #1094: read count-only v38 Stage3 output."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
VARIANT = "TIGER_2018_graphrecip_v39_nodepot_rq"
RUNS = sorted((ROOT / "results/stage3_T5Train" / VARIANT / "logs/Amazon_2018_Instruments").glob("*/test_final.json"), key=lambda p: p.stat().st_mtime)
if not RUNS: raise SystemExit("no test_final yet")
test = RUNS[-1]; final = json.loads(test.read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ev = {"schema":"genrec.issue1098.stage3/1","issue":1094,"variant":VARIANT,"run_dir":str(test.parent),"test_final":{"path":str(test),"sha256":sha(test)},"count_only":bool(final.get("stage3_count_only")),"metrics":{k:final.get(k) for k in ("n_eval","test_recall@5","test_recall@10","test_ndcg@5","test_ndcg@10","stage3_world_size","stage3_completed_epochs","stage3_checkpoint_sha256")},"layer_hits":final.get("layer_hits"),"predictions":final.get("predictions")}
if ev["layer_hits"] is None: raise SystemExit("no layer_hits")
(ROOT/"results/research/issue1098/STAGE3_EVIDENCE.json").write_text(json.dumps(ev,indent=2)+"\n"); print(json.dumps(ev,indent=2))
