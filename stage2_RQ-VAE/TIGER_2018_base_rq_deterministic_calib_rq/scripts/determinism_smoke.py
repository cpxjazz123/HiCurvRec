"""Issue #975 Phase A: two 10-epoch Stage2 runs; hash the artifacts for bitwise comparison.

Diagnostic only: imports the deterministic trainer, shortens EPOCHS to 10, and runs
the in-process single-card path. It does not modify any recorded production run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GENREC_SINGLE_GPU", "1")
# issue #975: cuBLAS and OpenMP read these before torch/numpy initialise; set them first.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import torch  # noqa: E402
import train_rqvae as T  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
T.EPOCHS = 10


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    T.main()
    sid = T.RESULT_DIR / "item_sids.json"
    ckpt = T.RESULT_DIR / "rqvae_best.pth"
    metrics = T.LOG_DIR / "training_metrics.jsonl"
    losses = []
    if metrics.is_file():
        for line in metrics.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "epoch" in record and "loss" in record:
                losses.append([record.get("epoch"), record.get("loss"), record.get("recon"),
                               record.get("codebook"), record.get("graph")])
    payload = {
        "schema": "genrec.issue975.phase_a/1",
        "epochs": T.EPOCHS,
        "sid_sha256": sha(sid) if sid.is_file() else None,
        "checkpoint_sha256": sha(ckpt) if ckpt.is_file() else None,
        "epoch_losses_sha256": hashlib.sha256(json.dumps(losses, sort_keys=True).encode()).hexdigest(),
        "epoch_losses": losses,
        "deterministic_flags": {
            "use_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "matmul_precision": str(torch.get_float32_matmul_precision()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("sid_sha256", "checkpoint_sha256",
                                              "epoch_losses_sha256", "deterministic_flags")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
