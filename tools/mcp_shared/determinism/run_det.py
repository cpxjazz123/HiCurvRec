"""Run one Stage2 ARM in a strictly deterministic child process (Issue #983).

The environment is set before torch is imported, then the ARM's
``train_rqvae.py`` is imported and ``main()`` is called with a diagnostic epoch
budget. No formal 1000-epoch run is started by this tool.

    python tools/mcp_shared/determinism/run_det.py --tree <ARM> --epochs 10 --out DIR
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def prepare_out(out: Path) -> None:
    """Create the redirected result/log directories a trainer saves into."""
    (out / "result").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", required=True, help="ARM tree path or reproduce/<arm>")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fast", action="store_true", help="measure TF32/FAST cost only; not a Phase A run")
    return parser.parse_args()


def resolve_tree(value: str) -> Path:
    path = Path(value)
    if path.is_dir():
        return path.resolve()
    for candidate in (REPO / "stage2_RQ-VAE" / value,
                      REPO / "stage2_RQ-VAE" / "reproduce" / value):
        if candidate.is_dir():
            return candidate.resolve()
    raise SystemExit("no ARM tree at " + str(value))


def main() -> None:
    args = parse()
    tree = resolve_tree(args.tree)
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    env = {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "PYTHONHASHSEED": str(args.seed), "GENREC_SINGLE_GPU": "1",
        "DETERMINISM_SEED": str(args.seed), "DETERMINISM_EPOCHS": str(args.epochs),
        "GENREC_DETERMINISM_OUT": str(out),
    }
    os.environ.update(env)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(tree))
    from tools.mcp_shared.determinism import core
    core.seed_everything(args.seed)
    if not args.fast:
        core.strict_determinism()
    core.install_kmeans(args.seed)
    core.install_capture()

    entry = tree / "train_rqvae.py"
    spec = importlib.util.spec_from_file_location("det_arm_" + tree.name, entry)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if hasattr(module, "EPOCHS"):
        module.EPOCHS = int(args.epochs)
    if hasattr(module, "SEED"):
        module.SEED = int(args.seed)
    # The ARM's own set_seed() often enables TF32/benchmark again; wrap it so the
    # strict settings survive the trainer's initialisation.
    if not args.fast and hasattr(module, "set_seed"):
        original_set_seed = module.set_seed

        def set_seed(seed, _original=original_set_seed):
            _original(seed)
            core.strict_determinism()

        module.set_seed = set_seed
    if not args.fast:
        core.strict_determinism()
    for attr in ("RESULT_DIR", "OUTPUT_SID", "OUTPUT_JSON", "CHECKPOINT", "LOG_DIR", "METRICS_PATH"):
        if hasattr(module, attr):
            name = {"RESULT_DIR": "result", "OUTPUT_SID": "sids_for_hgrec.npy",
                    "OUTPUT_JSON": "item_sids.json", "CHECKPOINT": "rqvae_best.pth",
                    "LOG_DIR": "logs", "METRICS_PATH": "logs/training_metrics.jsonl"}[attr]
            setattr(module, attr, out / name)
    prepare_out(out)
    started = time.time()
    if not hasattr(module, "main"):
        raise SystemExit("ARM has no main(): " + str(entry))
    import inspect
    audit = {"batches": []}
    if "scale_audit" in inspect.signature(module.main).parameters:
        module.main(scale_audit=audit)
        (out / "scale_audit_raw.json").write_text(json.dumps(audit, indent=2) + "\n")
    else:
        module.main()
    wall = time.time() - started
    metrics = out / "logs" / "training_metrics.jsonl"
    sid = out / "item_sids.json"
    if not sid.is_file() and (out / "sids_for_hgrec.npy").is_file():
        sid = out / "sids_for_hgrec.npy"
    block = core.determinism_block(arm=tree.name, seed=args.seed, epochs=args.epochs,
                                   metrics=metrics, sid=sid, wall_s=wall)
    (out / "run.json").write_text(json.dumps(block, indent=2) + "\n")
    print(json.dumps(block, indent=2))


if __name__ == "__main__":
    main()
