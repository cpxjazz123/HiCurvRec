"""Issue #709: unequal-chunk Eq. (2) weighting evidence.

Run from the repository root with the Stage2 interpreter.  Exercises the real
candidate encoder/decoder accumulation for 2+1, 1+2 and equal 2+2 chunks,
records the frozen 4096/4096/1700 coefficients, and regresses #708 and #707.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "9128a086903b58f502249729f2d83adb3419e09c"
SPLIT_RECORD = Path(
    "results/stage2_RQ-VAE/_runs/stage2_93cab1c481c64ba5b1a75b97cbb09fa8/"
    "TIGER_2018_drqk_rq/result/logs/training_metrics.jsonl")
sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in tree.rglob("*.py")
                   if "__pycache__" not in p.parts and "tests" not in p.parts)
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003,
                           sk_iters=50)


def run_chunks(base, batch, sizes, old_rule=False):
    model = copy.deepcopy(base)
    total = sum(sizes)
    accumulated = None
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        loss = train_rqvae.continuous_reconstruction_loss(
            drqk.continuous_reconstruction(model, chunk), chunk)
        scaled = (loss / len(sizes) if old_rule
                  else train_rqvae.continuous_chunk_loss(loss, chunk.shape[0], total))
        accumulated = scaled if accumulated is None else accumulated + scaled
        scaled.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()
             if p.grad is not None}
    return float(accumulated.detach()), grads


def run_single(base, batch):
    model = copy.deepcopy(base)
    loss = train_rqvae.continuous_reconstruction_loss(
        drqk.continuous_reconstruction(model, batch), batch)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()
             if p.grad is not None}
    return float(loss.detach()), grads


def max_diff(left, right):
    return max(float((left[n] - right[n]).abs().max()) for n in left)


def unequal_behavior():
    torch.manual_seed(5)
    base = RQVAE(cfg(), in_dim=8).eval()
    batch = torch.randn(3, 8)
    ref_loss, ref = run_single(base, batch)
    rows = []
    max_err = 0.0
    old_err = 0.0
    for sizes in ((2, 1), (1, 2)):
        got_loss, got = run_chunks(base, batch, sizes)
        old_loss, old = run_chunks(base, batch, sizes, old_rule=True)
        err = max(abs(got_loss - ref_loss), max_diff(got, ref))
        old = max(abs(old_loss - ref_loss), max_diff(old, ref))
        rows.append(f"{'+'.join(map(str, sizes))}: new_err={err:.3e}, old_err={old:.3e}")
        max_err = max(max_err, err)
        old_err = max(old_err, old)
    return {
        "name": "unequal_chunks_match_single_batch",
        "input": "3 random 8-D items, 2+1 and 1+2 chunks through the real encoder/decoder",
        "reference": "one batch Eq. (2) loss and pre-clip parameter gradients",
        "candidate": "; ".join(rows),
        "max_abs_error": max_err,
        "threshold": 1e-6,
        "passed": max_err <= 1e-6 and old_err > 1e-6,
        "old_rule_max_error": old_err,
    }


def frozen_coefficients():
    items = 9892
    chunks = (4096, 4096, 1700)
    old_per_item = [1.0 / (size * len(chunks)) for size in chunks]
    new_per_item = 1.0 / items
    tail_ratio = old_per_item[2] / old_per_item[0]
    exact = abs(sum(size * new_per_item for size in chunks) - 1.0)
    record = REPO / SPLIT_RECORD
    text = record.read_text(encoding="utf-8", errors="replace")
    has_count = '"train_items": 9892' in text
    return {
        "name": "frozen_split_exact_weights",
        "input": f"frozen train_items=9892, chunks={chunks} from {SPLIT_RECORD}",
        "reference": "each item has coefficient 1/9892; the old rule gives the 1700 tail 2.4094x a full-block item",
        "candidate": f"tail_ratio={tail_ratio:.6f}; sum(size*new_per_item) error={exact:.3e}; record has train_items=9892={has_count}",
        "max_abs_error": max(abs(tail_ratio - 2.4094117647058823), exact),
        "threshold": 1e-12,
        "passed": (abs(tail_ratio - 2.4094117647058823) <= 1e-12 and exact <= 1e-12
                   and has_count),
        "tail_ratio": tail_ratio,
        "split_record": str(SPLIT_RECORD),
        "split_record_sha256": sha256(record),
    }


def equal_behavior():
    torch.manual_seed(6)
    base = RQVAE(cfg(), in_dim=8).eval()
    batch = torch.randn(4, 8)
    ref_loss, ref = run_single(base, batch)
    got_loss, got = run_chunks(base, batch, (2, 2))
    old_loss, old = run_chunks(base, batch, (2, 2), old_rule=True)
    err = max(abs(got_loss - ref_loss), max_diff(got, ref))
    unchanged = max(abs(old_loss - ref_loss), max_diff(old, ref))
    return {
        "name": "equal_chunks_unchanged",
        "input": "4 random 8-D items split 2+2",
        "reference": "single-batch Eq. (2); old and new rules coincide for equal blocks",
        "candidate": f"new_error={err:.3e}; old_error={unchanged:.3e}",
        "max_abs_error": max(err, unchanged),
        "threshold": 1e-6,
        "passed": err <= 1e-6 and unchanged <= 1e-6,
    }


def equation2_behavior():
    torch.manual_seed(7)
    model = RQVAE(cfg(), in_dim=8).eval()
    batch = torch.randn(8, 8)
    reconstructed = drqk.continuous_reconstruction(model, batch)
    loss = train_rqvae.continuous_reconstruction_loss(reconstructed, batch)
    squared = (reconstructed - batch).pow(2).flatten(1).sum(-1).mean()
    loss.backward()
    rq_grads = [p.grad for layer in model.rq.vq_layers for p in layer.parameters()]
    leak = any(g is not None and float(g.abs().sum()) > 0 for g in rq_grads)
    err = abs(float(loss) - float(squared))
    return {
        "name": "equation2_coordinate_sum_and_no_quantizer",
        "input": "8 random 8-D items through decoder(encoder(x)) with the candidate loss",
        "reference": "#708: per-item coordinate sum, batch mean, lambda=0, RQ gradient zero",
        "candidate": f"loss error={err:.3e}; RQ leak={leak}",
        "max_abs_error": err,
        "threshold": 1e-6,
        "passed": err <= 1e-6 and not leak,
    }


def run_suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_drq_suite",
        "input": "full candidate suite from the repository root",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
        "command": f"{PY} -m pytest {TEST_DIR.relative_to(REPO)} -q (cwd=repo root)",
    }


def endpoint_regression():
    test = TEST_DIR / "test_drq_checkpoint_binding.py"
    proc = subprocess.run([PY, "-m", "pytest", str(test.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "endpoint_checkpoint_export_regression",
        "input": "Issue #707 binding test: 32 random 8-D items, seed 42",
        "reference": "fitted codebooks, residuals, triples and full SID survive save/reload",
        "candidate": tail,
        "max_abs_error": 0.0 if proc.returncode == 0 else 1.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    behaviors = [unequal_behavior(), frozen_coefficients(), equal_behavior(),
                 equation2_behavior(), run_suite(), endpoint_regression()]
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq")
    changed = [line for line in git("diff", "--name-only", BASE, "HEAD", "--",
                                    "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq").splitlines()
               if line]
    payload = {
        "candidate": {
            "arm": "TIGER_2018_drqk_rq",
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq",
            "commit": commit,
            "source_digest": source_digest(TREE),
            "config_sha256": None,
            "config": {},
            "config_path": "",
        },
        "reference": {
            "id": "arXiv:2606.01844v1",
            "artifacts": [
                {"path": "reprodce_data/md/06_DRQ.md",
                 "sha256": sha256(REPO / "reprodce_data/md/06_DRQ.md")},
                {"path": "reprodce_data/SOURCES.md",
                 "sha256": sha256(REPO / "reprodce_data/SOURCES.md")},
            ],
            "equations": "section 4 Eq. (2): one update uses the mean over all epoch items",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue709.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"commit={commit}")
    print(f"source_digest={payload['candidate']['source_digest']}")
    for b in behaviors:
        print(("PASS " if b["passed"] else "FAIL ") + b["name"] + ": " + b["candidate"])
    print(f"verdict={payload['verdict']}")
    print(f"evidence={target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
