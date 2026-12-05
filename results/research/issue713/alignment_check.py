"""Issue #713: frozen single-GPU endpoint accepts CPU catalog embeddings.

Run from the repository root with the Stage2 interpreter and CUDA available.
The checker reproduces the old device mismatch, runs the repaired real
endpoint helper with CPU embeddings and a CUDA model, compares tokens/SID with
an independent direct reference on the same device, reloads the checkpoint,
and covers the CPU fallback.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "badbabc45b4f546247a35663749e7a6df862acb6"
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in tree.rglob("*.py")
                   if "__pycache__" not in p.parts and "tests" not in p.parts)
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


def direct_tokens(model, embeddings):
    residual = model.encoder(embeddings)
    tokens = []
    for layer in model.rq.vq_layers:
        centers = layer.get_code_embs().detach()
        dist = (residual[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
        idx = torch.argmin(dist, dim=-1)
        tokens.append(idx)
        residual = residual - centers[idx]
    return torch.stack(tokens, dim=-1)


def endpoint_run(work: Path, device):
    torch.manual_seed(0)
    model = RQVAE(cfg(), in_dim=8).to(device).eval()
    embeddings = torch.randn(24, 8)  # CPU catalog tensor
    ckpt = work / f"rqvae_best_{device.type}.pth"
    sid_path = work / f"sids_{device.type}.npy"
    json_path = work / f"item_sids_{device.type}.json"
    raw, sid, _ = train_rqvae.save_final_checkpoint_and_export(
        model, embeddings, ckpt, sid_path, json_path, [4, 4, 4],
        final_collision=0.25, epoch=7, seed=42)
    old_error = ""
    if device.type == "cuda":
        try:
            model.get_indices(embeddings)
        except RuntimeError as exc:
            old_error = str(exc).splitlines()[0]
    moved = embeddings.to(device)
    reference = direct_tokens(model, moved).cpu().numpy()
    payload = torch.load(ckpt, map_location=device)
    loaded = RQVAE(cfg(), in_dim=8).to(device).eval()
    loaded.load_state_dict(payload["state_dict"])
    reloaded = loaded.get_indices(moved).cpu().numpy()
    centers_equal = all(
        torch.equal(loaded.rq.vq_layers[i].get_code_embs(),
                    model.rq.vq_layers[i].get_code_embs()) for i in range(3))
    sid_load = np.load(sid_path)
    passed = (np.array_equal(raw, reference) and np.array_equal(sid[:, :3], raw)
              and np.array_equal(sid_load, sid) and np.array_equal(reloaded, raw)
              and centers_equal
              and (device.type == "cpu" or "Expected all tensors to be on the same device" in old_error))
    return {
        "device": str(device),
        "raw_matches_reference": bool(np.array_equal(raw, reference)),
        "sid_matches": bool(np.array_equal(sid_load, sid)),
        "reload_matches": bool(np.array_equal(reloaded, raw)),
        "centers_equal": centers_equal,
        "old_error": old_error,
        "passed": passed,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for issue #713")
    work = Path(tempfile.mkdtemp(prefix="issue713_", dir=str(REPO / "results/research/issue713")))
    try:
        cuda = endpoint_run(work, torch.device("cuda:0"))
        cpu = endpoint_run(work, torch.device("cpu"))
    finally:
        shutil.rmtree(work)
    suite = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                           cwd=REPO, text=True, capture_output=True)
    suite_tail = (suite.stdout + suite.stderr).strip().splitlines()[-1]
    binding = subprocess.run([PY, "-m", "pytest",
                              str((TEST_DIR / "test_drq_checkpoint_binding.py").relative_to(REPO)), "-q"],
                             cwd=REPO, text=True, capture_output=True)
    binding_tail = (binding.stdout + binding.stderr).strip().splitlines()[-1]
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq").splitlines())
    behaviors = [
        {
            "name": "cuda_model_with_cpu_catalog_embeddings",
            "input": "24 random 8-D CPU embeddings, CUDA model, real endpoint helper",
            "reference": "direct CUDA direct-squared-distance recursion after moving the same embeddings",
            "candidate": f"device={cuda['device']}; reference_equal={cuda['raw_matches_reference']}; sid_equal={cuda['sid_matches']}; reload_equal={cuda['reload_matches']}; centers_equal={cuda['centers_equal']}; old_export_error={cuda['old_error']}",
            "max_abs_error": 0.0 if cuda["passed"] else 1.0,
            "threshold": 0.0,
            "passed": cuda["passed"],
        },
        {
            "name": "cpu_fallback",
            "input": "the same helper with a CPU model and CPU embeddings",
            "reference": "direct CPU recursion; save and reload exact",
            "candidate": f"reference_equal={cpu['raw_matches_reference']}; sid_equal={cpu['sid_matches']}; reload_equal={cpu['reload_matches']}; centers_equal={cpu['centers_equal']}",
            "max_abs_error": 0.0 if cpu["passed"] else 1.0,
            "threshold": 0.0,
            "passed": cpu["passed"],
        },
        {
            "name": "candidate_drq_suite",
            "input": "full candidate suite including #707-#712 regressions",
            "reference": "all tests pass",
            "candidate": suite_tail,
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": suite.returncode == 0,
        },
        {
            "name": "three_layer_save_reload_binding",
            "input": "Issue #707 binding test",
            "reference": "fitted centroids, residuals, indices and full SID reload exactly",
            "candidate": binding_tail,
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": binding.returncode == 0,
        },
        {
            "name": "only_endpoint_device_move_and_new_test_changed",
            "input": f"git diff {BASE}..HEAD under the candidate tree",
            "reference": "only train_rqvae.py endpoint device move and the new device test",
            "candidate": ", ".join(changed),
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": changed == [
                "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq/tests/test_endpoint_device.py",
                "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq/train_rqvae.py",
            ],
        },
    ]
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq")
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
            "equations": "section 4.2: same frozen encoder and fitted centroids produce the SID",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue713.json")
    target.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"commit={commit}")
    print(f"source_digest={payload['candidate']['source_digest']}")
    for b in behaviors:
        print(("PASS " if b["passed"] else "FAIL ") + b["name"] + ": " + str(b["candidate"]))
    print(f"verdict={payload['verdict']}")
    print(f"evidence={target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
