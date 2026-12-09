"""Issue #989 B/C: test-only Stage3 evaluation on one SID + checkpoint."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SID = (REPO / "results/stage2_RQ-VAE/_runs/stage2_8e2140d4d49e49ee8af596079bcb8579/"
       "TIGER_2018_base_rq_singlecard_calib_rq/result/item_sids.json")
CKPT = (REPO / "results/stage3_T5Train/TIGER_2018_base_rq_singlecard_calib_rq/ckpt/"
        "Amazon_2018_Instruments/Dec-09-2026_17-33-51/HG_Rec_best.pth")
VARIANT = "TIGER_2018_base_rq_singlecard_calib_rq"


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("eager", "infer_compile", "batch1024"), required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["GENREC_DETERMINISTIC"] = "1"
    os.environ["GENREC_SINGLE_GPU"] = "1"
    os.environ["DETERMINISM_SEED"] = "42"
    sys.path.insert(0, str(REPO / "stage3_T5Train"))
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location(
        "genrec_stage3_bc", REPO / "stage3_T5Train/train_HG-Rec.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = str(SID)
    trainer.RQVAE_VARIANT = VARIANT
    trainer.NUM_EPOCHS = 0
    trainer.NO_EVAL = True
    trainer.SKIP_TEST = False
    trainer.TEST_ONLY_CKPT = str(CKPT)
    # Diagnostic test-only run: the archive trace contract rejects zero completed
    # epochs, and the trace is not needed for a metric/timing comparison.
    trainer.RECORD_DECODE_TRACE = False
    trainer.LOG_PATH = str(out / "logs") + os.sep
    trainer.SAVE_PATH = str(out / "ckpt") + os.sep
    if args.mode == "batch1024":
        trainer.SINGLE_GPU_INFER_SIZE = 1024
    if args.mode == "infer_compile":
        original = trainer.evaluate

        def evaluate(model, *a, **kw):
            t5 = getattr(model, "model", model)
            t5.encoder = torch.compile(t5.encoder, mode="default", dynamic=False)
            t5.decoder = torch.compile(t5.decoder, mode="default", dynamic=False)
            t5.lm_head = torch.compile(t5.lm_head, mode="default", dynamic=False)
            return original(model, *a, **kw)

        trainer.evaluate = evaluate
    started = time.time()
    trainer.main()
    wall = time.time() - started
    finals = list(out.rglob("test_final.json"))
    final = json.loads(max(finals, key=lambda p: p.stat().st_mtime).read_text()) if finals else {}
    metrics = {k: final.get(k) for k in
               ("n_eval", "test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10",
                "sid_sha256", "stage3_checkpoint_sha256")}
    payload = {"schema": "genrec.issue989.phase_bc/1", "mode": args.mode,
               "wall_s": round(wall, 3), "test_final": str(finals[0]) if finals else None,
               "metrics": metrics, "out": str(out)}
    (out / "run.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
