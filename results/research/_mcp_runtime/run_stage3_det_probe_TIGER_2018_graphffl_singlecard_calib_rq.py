"""Issue #988: two-epoch deterministic Stage3 probe for one SID."""
import importlib.util
import os
import sys

SID = '/fs04/ar57/wenyu/GeneRec/results/stage2_RQ-VAE/_runs/stage2_8d6d008a83c0443f9f290108b570245c/TIGER_2018_graphffl_singlecard_calib_rq/result/item_sids.json'
VARIANT = 'TIGER_2018_graphffl_singlecard_calib_rq'
STAGE3_DIR = '/fs04/ar57/wenyu/GeneRec/stage3_T5Train'
OUT = os.environ.get("GENREC_DET_PROBE_OUT", '/fs04/ar57/wenyu/GeneRec/results/research/issue988/gate/TIGER_2018_graphffl_singlecard_calib_rq')

os.environ["GENREC_DETERMINISTIC"] = "1"
os.environ["GENREC_SINGLE_GPU"] = "1"
os.environ["GENREC_STAGE3_LAUNCHED"] = "1"


def main():
    if STAGE3_DIR not in sys.path:
        sys.path.insert(0, STAGE3_DIR)
    spec = importlib.util.spec_from_file_location(
        "genrec_stage3_det_probe", os.path.join(STAGE3_DIR, "train_HG-Rec.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the Stage3 trainer")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = SID
    trainer.RQVAE_VARIANT = VARIANT
    trainer.NUM_EPOCHS = 2
    trainer.NO_EVAL = True
    trainer.SKIP_TEST = True
    trainer.LOG_PATH = os.path.join(OUT, "logs") + os.sep
    trainer.SAVE_PATH = os.path.join(OUT, "ckpt") + os.sep
    trainer.main()


if __name__ == "__main__":
    main()
