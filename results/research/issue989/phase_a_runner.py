"""Issue #989 Phase A: 10-epoch Stage3 training, baseline vs training compile."""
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
VARIANT = "TIGER_2018_base_rq_singlecard_calib_rq"


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("baseline", "compile"), required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--out", required=True)
    return p.parse_args()


def tree_sha(root: Path) -> str | None:
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    files = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            files += 1
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest() if files else None


def param_sha(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def epoch_loss_sha(root: Path) -> str | None:
    files = list(root.rglob("training_metrics.jsonl"))
    if not files:
        return None
    digest = hashlib.sha256()
    seen = 0
    for line in max(files, key=lambda p: p.stat().st_mtime).read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("event") == "train" and "loss" in row:
            digest.update(repr((row.get("epoch"), row["loss"])).encode())
            digest.update(b"\n")
            seen += 1
    return digest.hexdigest() if seen else None


def main():
    args = parse()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    (out / "ckpt").mkdir(exist_ok=True)
    if args.mode == "baseline":
        os.environ["GENREC_DETERMINISTIC"] = "1"
    else:
        os.environ.pop("GENREC_DETERMINISTIC", None)
    os.environ["GENREC_SINGLE_GPU"] = "1"
    os.environ["DETERMINISM_SEED"] = "42"
    sys.path.insert(0, str(REPO / "stage3_T5Train"))
    import importlib.util
    import torch
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    spec = importlib.util.spec_from_file_location(
        "genrec_stage3_phase_a", REPO / "stage3_T5Train/train_HG-Rec.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = str(SID)
    trainer.RQVAE_VARIANT = VARIANT
    trainer.NUM_EPOCHS = args.epochs
    trainer.NO_EVAL = True
    trainer.SKIP_TEST = True
    trainer.FAST = False
    trainer.COMPILE = args.mode == "compile"
    trainer.COMPILE_MODE = "default"
    trainer.LOG_PATH = str(out / "logs") + os.sep
    trainer.SAVE_PATH = str(out / "ckpt") + os.sep
    capture = {"init_sha": None}
    orig_zero = torch.optim.Optimizer.zero_grad

    def zero_grad(self, *args, **kwargs):
        if capture["init_sha"] is None:
            params = [p for group in self.param_groups for p in group["params"]]
            digest = hashlib.sha256()
            for tensor in params:
                digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
            capture["init_sha"] = digest.hexdigest()
        return orig_zero(self, *args, **kwargs)

    torch.optim.Optimizer.zero_grad = zero_grad
    started = time.time()
    trainer.main()
    wall = time.time() - started
    torch.optim.Optimizer.zero_grad = orig_zero
    payload = {
        "schema": "genrec.issue989.phase_a_run/1", "mode": args.mode,
        "epochs": args.epochs, "wall_s": round(wall, 3),
        "s_per_epoch": round(wall / args.epochs, 3),
        "epoch_loss_sha": epoch_loss_sha(out),
        "init_sha": capture["init_sha"],
        "checkpoint_sha": tree_sha(out / "ckpt"),
        "sid_sha": hashlib.sha256(Path(SID).read_bytes()).hexdigest(),
        "out": str(out),
    }
    (out / "run.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
