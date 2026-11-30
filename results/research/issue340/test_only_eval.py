"""Test-only single-GPU evaluation of a Stage3 checkpoint under the fixed deterministic beam.

Used after the DDP eval's prediction ranks could not be reproduced by the read-only replay (the
beam tie-breaks).  The eval runs the trainer's own evaluate with the stable-sort beam, writing a
fresh predictions/test_final in the arm's log tree; the trace producer then reproduces the ranks.
"""
import importlib.util
import os
import sys

os.environ["GENREC_SINGLE_GPU"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
STAGE3 = "/fs04/ar57/wenyu/GeneRec/stage3_T5Train"
sys.path.insert(0, STAGE3)

ARM, SID, CKPT = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
spec = importlib.util.spec_from_file_location("genrec_stage3_testonly", os.path.join(STAGE3, "train_HG-Rec.py"))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
root = "/fs04/ar57/wenyu/GeneRec/results/stage3_T5Train"
trainer.CODE_PATH = SID
trainer.RQVAE_VARIANT = ARM
trainer.LOG_PATH = os.path.join(root, ARM, "logs") + os.sep
trainer.SAVE_PATH = os.path.join(root, ARM, "ckpt") + os.sep
trainer.PER_USER_DUMP = True
trainer.NUM_EPOCHS = 0
trainer.TEST_ONLY_CKPT = CKPT
trainer.main()
