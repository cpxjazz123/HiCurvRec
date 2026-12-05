"""Issue #712: DRQ export subtracts the hard-lookup centroid exactly.

Run from the repository root with the Stage2 interpreter.  Exercises the
float32 counterexample, normal and true-tie inputs, all three layers, and the
real endpoint fit/save/export/reload path against an independent direct
squared-distance recursion.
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
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "db782d186f5fdff25bd3c52fc991b8b2b3624d32"
sys.path.insert(0, str(TREE))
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


def cfg(layers=3, size=4, dim=4):
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=layers,
                           codebook_size=tuple([size] * layers), codebook_dim=dim,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def direct_tokens(model, latent):
    residual = latent.clone()
    tokens = []
    residuals = []
    for layer in model.rq.vq_layers:
        centers = layer.get_code_embs().detach()
        dist = (residual[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
        idx = torch.argmin(dist, dim=-1)
        tokens.append(idx)
        residual = residual - centers[idx]
        residuals.append(residual.clone())
    return torch.stack(tokens, -1), residuals


def small_model():
    torch.manual_seed(0)
    model = RQVAE(cfg(3, 4, 1), in_dim=1).eval()
    model.encoder = nn.Identity()
    first = torch.tensor([[1.0 + 2.0 ** -23], [100.0], [200.0], [300.0]])
    second = torch.tensor([[-1.0], [-1.0 + 2.0 ** -24], [50.0], [80.0]])
    third = torch.tensor([[0.5], [1.5], [2.5], [3.5]])
    for layer, values in zip(model.rq.vq_layers, (first, second, third)):
        layer.embed.weight.data.copy_(values)
    return model


def counterexample():
    model = small_model()
    latent = torch.tensor([[2.0 ** -24]])
    got = model.get_indices(latent)
    expected, residuals = direct_tokens(model, latent)
    old_tokens = []
    old_residual = latent
    for layer in model.rq.vq_layers:
        centers = layer.get_code_embs().detach()
        old_idx = torch.argmin(
            (old_residual[:, None, :] - centers[None, :, :]).pow(2).sum(-1), -1)
        old_tokens.append(old_idx)
        quant = old_residual + (centers[old_idx] - old_residual).detach()
        old_residual = old_residual - quant
    old = torch.stack(old_tokens, -1)
    return {
        "name": "export_hard_lookup_residual",
        "input": "r=2^-24, c1=1+2^-23, level-2 centroids -1 and -1+2^-24",
        "reference": "direct hard lookup gives first-next residual -1 and tokens [0,0,0]",
        "candidate": f"old_tokens={old.tolist()}; new_tokens={got.tolist()}; last_residual={residuals[-1].tolist()}",
        "max_abs_error": float((got - expected).abs().max()) if got.shape == expected.shape else 1.0,
        "threshold": 0.0,
        "passed": (old.tolist() == [[0, 1, 0]] and got.tolist() == [[0, 0, 0]]
                   and torch.equal(got, expected)),
    }


def normal_and_tie():
    torch.manual_seed(11)
    model = RQVAE(cfg(3, 4, 4), in_dim=4).eval()
    samples = torch.randn(64, 4)
    got = model.get_indices(samples)
    expected, _ = direct_tokens(model, model.encoder(samples).detach())
    normal_err = int((got != expected).sum())
    tie_model = RQVAE(cfg(3, 4, 4), in_dim=4).eval()
    tie_model.rq.vq_layers[0].embed.weight.data[1:] = \
        tie_model.rq.vq_layers[0].embed.weight.data[0]
    tie_samples = torch.randn(8, 4)
    tie_got = tie_model.get_indices(tie_samples)
    tie_expected, _ = direct_tokens(tie_model, tie_model.encoder(tie_samples).detach())
    tie_err = int((tie_got != tie_expected).sum())
    tie_first = int(tie_got[:, 0].max()) == 0
    return {
        "name": "normal_and_true_tie",
        "input": "64 random 4-D items and a duplicated level-1 codebook",
        "reference": "independent direct squared-distance recursion; true tie uses first index",
        "candidate": f"normal mismatches={normal_err}/64; tie mismatches={tie_err}/8; first-code max={int(tie_got[:, 0].max())}",
        "max_abs_error": float(normal_err + tie_err),
        "threshold": 0.0,
        "passed": normal_err == 0 and tie_err == 0 and tie_first,
    }


def endpoint_reload():
    torch.manual_seed(12)
    model = RQVAE(cfg(3, 4, 4), in_dim=4).eval()
    embeddings = torch.randn(32, 4)
    work = Path(tempfile.mkdtemp(prefix="issue712_", dir=str(REPO / "results/research/issue712")))
    try:
        ckpt = work / "rqvae_best.pth"
        sid_path = work / "sids_for_hgrec.npy"
        json_path = work / "item_sids.json"
        raw, sid, _ = train_rqvae.save_final_checkpoint_and_export(
            model, embeddings, ckpt, sid_path, json_path, [4, 4, 4],
            final_collision=0.25, epoch=7, seed=42)
        payload = torch.load(ckpt, map_location="cpu")
        loaded = RQVAE(cfg(3, 4, 4), in_dim=4).eval()
        loaded.load_state_dict(payload["state_dict"])
        reloaded = loaded.get_indices(embeddings).cpu().numpy()
        direct, _ = direct_tokens(loaded, loaded.encoder(embeddings).detach())
        centers_equal = all(
            torch.equal(payload["state_dict"][f"rq.vq_layers.{i}.embed.weight"],
                        loaded.rq.vq_layers[i].embed.weight)
            for i in range(3))
        sid_load = np.load(sid_path)
        passed = (np.array_equal(reloaded, raw) and np.array_equal(direct.numpy(), raw)
                  and np.array_equal(sid[:, :3], raw) and np.array_equal(sid_load, sid)
                  and centers_equal)
        return {
            "name": "endpoint_fit_save_export_reload",
            "input": "32 random 4-D items through the real endpoint helper, then checkpoint reload",
            "reference": "one fit; reloaded centroids, three indices and full SID equal the export",
            "candidate": f"reload_equal={np.array_equal(reloaded, raw)}; direct_equal={np.array_equal(direct.numpy(), raw)}; centers_equal={centers_equal}; sid_equal={np.array_equal(sid_load, sid)}",
            "max_abs_error": 0.0 if passed else 1.0,
            "threshold": 0.0,
            "passed": passed,
        }
    finally:
        shutil.rmtree(work)


def run_test(selector: Path):
    proc = subprocess.run([PY, "-m", "pytest", str(selector.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return proc.returncode == 0, tail


def main() -> None:
    ok_suite, suite_tail = run_test(TEST_DIR)
    ok_binding, binding_tail = run_test(TEST_DIR / "test_drq_checkpoint_binding.py")
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq").splitlines())
    behaviors = [counterexample(), normal_and_tie(), endpoint_reload(),
                 {
                     "name": "candidate_drq_suite",
                     "input": "full candidate suite including #707-#711 regressions",
                     "reference": "all tests pass",
                     "candidate": suite_tail,
                     "max_abs_error": 0.0,
                     "threshold": 0.0,
                     "passed": ok_suite,
                 },
                 {
                     "name": "three_layer_save_reload_binding",
                     "input": "Issue #707 binding test",
                     "reference": "fitted centroids, residuals, indices and full SID reload exactly",
                     "candidate": binding_tail,
                     "max_abs_error": 0.0,
                     "threshold": 0.0,
                     "passed": ok_binding,
                 },
                 {
                     "name": "only_vq_forward_and_new_test_changed",
                     "input": f"git diff {BASE}..HEAD under the candidate tree",
                     "reference": "only model/layers.py and the new export residual test",
                     "candidate": ", ".join(changed),
                     "max_abs_error": 0.0,
                     "threshold": 0.0,
                     "passed": changed == [
                         "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq/model/layers.py",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq/tests/test_export_hard_residual.py",
                     ],
                 }]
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
            "equations": "section 4.2: r_next = r - c_selected with the hard lookup centroid",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue712.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"commit={commit}")
    print(f"source_digest={payload['candidate']['source_digest']}")
    for b in behaviors:
        print(("PASS " if b["passed"] else "FAIL ") + b["name"] + ": " + str(b["candidate"]))
    print(f"verdict={payload['verdict']}")
    print(f"evidence={target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
