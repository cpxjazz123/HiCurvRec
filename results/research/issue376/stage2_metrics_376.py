from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_b5142f27589242988f583ae2c6a1bffb/TIGER_2018_finehop_rq/result"
SID = RUN / "item_sids.json"
ARM, RUN_ID = "TIGER_2018_finehop_rq", "stage2_b5142f27589242988f583ae2c6a1bffb"
import sys; sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    payload = json.loads(SID.read_text()); rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"; train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    cat = catalogue_metrics(rows); val = validation_metrics(rows, pq.read_table(valid, columns=["history","seen_history","target"]).to_pylist())
    digest = sha(SID)
    out = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    report = {"schema":"genrec.issue376.stage2_metrics/1","arm":ARM,"run_id":RUN_ID,
              "sid":{"path":str(SID),"sha256":digest},
              "inputs":{"train":{"path":str(train),"sha256":sha(train)},"valid":{"path":str(valid),"sha256":sha(valid)}},
              "catalogue":cat,"validation":val,"output":str(out),"read_stage3_scores":False,
              "evaluator":{"path":str(Path(__file__).resolve()),"sha256":sha(Path(__file__).resolve())}}
    text=json.dumps(report,indent=1)+"\n"; out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and out.read_text()!=text: raise SystemExit("refuse overwrite")
    out.write_text(text)
    print(json.dumps({"collision":cat["l3_collision"],"occupancy":cat["codebook_occupancy"],
                      "distinct_l2":cat["distinct_l2_prefixes"],"distinct_l3":cat["distinct_l3_triples"],
                      "l1_hard_er":val["l1_hard_er"],"l1_pos":val["l1_positive_hit_rate"],
                      "l1_neg":val["l1_negative_hit_probability"]},indent=1)); print("record",out)
if __name__=="__main__": main()
