"""Issue #990: test-only Stage3 evaluation in COUNT_ONLY mode."""
import hashlib, json, os, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SID = (REPO / "results/stage2_RQ-VAE/_runs/stage2_8e2140d4d49e49ee8af596079bcb8579/"
       "TIGER_2018_base_rq_singlecard_calib_rq/result/item_sids.json")
CKPT = (REPO / "results/stage3_T5Train/TIGER_2018_base_rq_singlecard_calib_rq/ckpt/"
        "Amazon_2018_Instruments/Dec-09-2026_17-33-51/HG_Rec_best.pth")
VARIANT = "TIGER_2018_base_rq_singlecard_calib_rq"
OUT = Path(__file__).resolve().parent / "count_only"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["GENREC_COUNT_ONLY"] = "1"
os.environ["GENREC_DETERMINISTIC"] = "1"
os.environ["GENREC_SINGLE_GPU"] = "1"
os.environ["DETERMINISM_SEED"] = "42"
sys.path.insert(0, str(REPO / "stage3_T5Train"))
import importlib.util
import torch
spec = importlib.util.spec_from_file_location("genrec_stage3_count", REPO / "stage3_T5Train/train_HG-Rec.py")
trainer = importlib.util.module_from_spec(spec); spec.loader.exec_module(trainer)
trainer.CODE_PATH = str(SID); trainer.RQVAE_VARIANT = VARIANT
trainer.NUM_EPOCHS = 0; trainer.NO_EVAL = True; trainer.SKIP_TEST = False
trainer.TEST_ONLY_CKPT = str(CKPT)
trainer.LOG_PATH = str(OUT / "logs") + os.sep
trainer.SAVE_PATH = str(OUT / "ckpt") + os.sep
started = time.time(); trainer.main(); wall = time.time() - started
finals = list(OUT.rglob("test_final.json"))
final = json.loads(max(finals, key=lambda p: p.stat().st_mtime).read_text()) if finals else {}
gen = finals[0].parent if finals else None
artifacts = {
    "decode_trace_shards": sorted(str(p) for p in gen.rglob("decode_trace_shards")) if gen else [],
    "decode_trace_npz": sorted(str(p) for p in gen.rglob("decode_trace.npz")) if gen else [],
    "decode_trace_table": sorted(str(p) for p in gen.rglob("decode_trace_table.csv")) if gen else [],
    "decode_trace_manifest": sorted(str(p) for p in gen.rglob("decode_trace_manifest.json")) if gen else [],
    "predictions": sorted(str(p) for p in gen.rglob("predictions")) if gen else [],
}
payload = {"schema": "genrec.issue990.count_only/1", "wall_s": round(wall, 3),
           "test_final": str(finals[0]) if finals else None,
           "layer_hits": final.get("layer_hits"),
           "stage3_count_only": final.get("stage3_count_only"),
           "metrics": {k: final.get(k) for k in ("n_eval", "test_recall@10", "test_ndcg@10",
                                                 "sid_sha256", "stage3_checkpoint_sha256")},
           "artifacts": artifacts, "out": str(OUT)}
(OUT / "run.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
