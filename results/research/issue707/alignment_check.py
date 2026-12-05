#!/usr/bin/env python3
"""Issue #707 alignment evidence: DRQ endpoint checkpoint uses the fitted codebook.

The endpoint must fit the post-hoc residual K-Means once, then save that same
encoder/codebook state and export the SID from it.  The checker calls the real
endpoint helper, reloads its checkpoint, and compares against an independent
recursive KMeans reference.  It also rechecks the continuous-stage separation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.cluster import KMeans

REPO = Path(__file__).resolve().parents[3]
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "5ef715bf2775a6be6b9692e0354ba3d1a7188a52"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_drqk_rq/alignment")
MD = "reprodce_data/md/06_DRQ.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402

THRESHOLD = 1e-6
BEHAVIORS: list[dict] = []


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in tree.rglob("*.py")
                   if "__pycache__" not in p.parts and "tests" not in p.parts)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _candidate() -> dict:
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", TREE_REL],
        text=True).strip()
    return {
        "arm": "TIGER_2018_drqk_rq",
        "tree": TREE_REL,
        "commit": commit,
        "source_digest": _source_digest(TREE),
        "config_sha256": None,
        "config": {},
        "config_path": "",
    }


def _add(name: str, given: str, reference: str, candidate: str,
         error: float, threshold: float, passed: bool, **extra) -> None:
    payload = {
        "name": name,
        "input": given,
        "reference": reference,
        "candidate": candidate,
        "max_abs_error": float(error),
        "threshold": float(threshold),
        "passed": bool(passed),
        "artifact": "results/research/issue707/REPORT.md",
    }
    payload.update(extra)
    BEHAVIORS.append(payload)
    print(("[PASS] " if passed else "[FAIL] ") + name)


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003,
                           sk_iters=50)


def _reference_fit(model, embeddings, seed=42):
    reference = copy.deepcopy(model)
    residual = reference.encoder(embeddings).detach()
    for level, layer in enumerate(reference.rq.vq_layers):
        centers = KMeans(n_clusters=layer.n_embed, n_init=1,
                         random_state=seed + level, max_iter=300
                         ).fit(residual.detach().cpu().numpy()).cluster_centers_
        centers = torch.tensor(centers, dtype=residual.dtype)
        layer.embed.weight.data.copy_(centers)
        indices = torch.argmin(layer._distances(residual), dim=-1)
        residual = residual - layer.embed.weight[indices]
    with torch.no_grad():
        tokens = reference.get_indices(embeddings).cpu().numpy().astype(np.int64)
    return reference, tokens


def _grad_norm(parameters):
    return sum(float(p.grad.abs().sum()) for p in parameters
               if p.grad is not None)


def check_endpoint_binding():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=8).eval()
    embeddings = torch.randn(32, 8)
    reference, reference_tokens = _reference_fit(model, embeddings, seed=42)
    before = copy.deepcopy(model)
    with torch.no_grad():
        initial_tokens = before.get_indices(embeddings).cpu().numpy()
    pre_fit_codebooks = {
        level: model.rq.vq_layers[level].embed.weight.detach().clone()
        for level in range(3)
    }
    scratch = REPO / "results/research/issue707/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as raw:
        root = Path(raw)
        checkpoint = root / "rqvae_best.pth"
        sid_path = root / "sids_for_hgrec.npy"
        json_path = root / "item_sids.json"
        raw_tokens, sid, report = train_rqvae.save_final_checkpoint_and_export(
            model, embeddings, checkpoint, sid_path, json_path,
            [4, 4, 4], final_collision=0.25, epoch=7, seed=42)
        payload = torch.load(checkpoint, map_location="cpu")
        saved_sid = np.load(sid_path)
        report_payload = json.loads(json_path.read_text())
    saved = payload["state_dict"]
    fitted = {name: value.detach().clone()
              for name, value in model.state_dict().items()}
    centroid_errors = []
    saved_errors = []
    for level in range(3):
        key = f"rq.vq_layers.{level}.embed.weight"
        centroid_errors.append(float((saved[key] - fitted[key]).abs().max()))
        saved_errors.append(float((saved[key] - reference.state_dict()[key]).abs().max()))
    loaded = RQVAE(_cfg(), in_dim=8).eval()
    loaded.load_state_dict(saved)
    with torch.no_grad():
        reloaded_tokens = loaded.get_indices(embeddings).cpu().numpy().astype(np.int64)
    expected_payload = {str(i): [int(x) for x in row] for i, row in enumerate(sid)}
    changed = int((initial_tokens != raw_tokens).any(axis=1).sum())
    old_prefit_diff = max(float((saved[f"rq.vq_layers.{l}.embed.weight"]
                                 - pre_fit_codebooks[l]).abs().max())
                          for l in range(3))
    encoder_ok = all(
        torch.equal(before.state_dict()[name], model.state_dict()[name])
        for name in before.state_dict() if name.startswith("encoder."))
    passed = (max(centroid_errors) <= THRESHOLD
              and max(saved_errors) <= THRESHOLD
              and np.array_equal(reloaded_tokens, raw_tokens)
              and np.array_equal(reference_tokens, raw_tokens)
              and np.array_equal(sid[:, :3], raw_tokens)
              and np.array_equal(saved_sid, sid)
              and report_payload == expected_payload
              and changed > 0
              and old_prefit_diff > THRESHOLD
              and encoder_ok
              and report["seed"] == 42)
    _add(
        "endpoint_checkpoint_contains_the_fitted_codebooks",
        "32 random 8-D items, three 4-way residual KMeans levels, seed 42; "
        "real save/export helper, then checkpoint reload",
        "fit once, save that encoder/codebook state, and export the same recursive "
        "residual KMeans indices; reload must reproduce the SID",
        f"centroid errors={centroid_errors}; independent-reference errors="
        f"{saved_errors}; changed original triples={changed}/32; "
        f"pre-fit-vs-saved max={old_prefit_diff:.3e}; reload equal="
        f"{np.array_equal(reloaded_tokens, raw_tokens)}; reference equal="
        f"{np.array_equal(reference_tokens, raw_tokens)}; encoder unchanged={encoder_ok}",
        max(centroid_errors + saved_errors), THRESHOLD, passed,
        dtype="float32",
        changed_triples=changed,
        old_prefit_vs_saved=old_prefit_diff,
    )


def check_continuous_stage():
    torch.manual_seed(1)
    model = RQVAE(_cfg(), in_dim=8).eval()
    batch = torch.randn(16, 8)
    got = drqk.continuous_reconstruction(model, batch)
    expected = model.decoder(model.encoder(batch))
    loss = (got - batch).pow(2).mean()
    loss.backward()
    rq_grads = [p.grad for layer in model.rq.vq_layers for p in layer.parameters()]
    rq_leak = any(g is not None and float(g.abs().sum()) > 0 for g in rq_grads)
    enc = _grad_norm(model.encoder.parameters())
    dec = _grad_norm(model.decoder.parameters())
    value_error = float((got - expected).abs().max())
    passed = value_error <= THRESHOLD and not rq_leak and enc > 0 and dec > 0
    _add(
        "continuous_stage_still_bypasses_the_quantizer",
        "16 random 8-D items through the real encoder/decoder and the "
        "continuous reconstruction used by the Stage2 loop",
        "paper Sec. 4: decoder(encoder(x)) only; encoder and decoder receive "
        "gradients, the RQ stack and commitment loss receive none",
        f"reconstruction error={value_error:.3e}; encoder grad={enc:.6f}; "
        f"decoder grad={dec:.6f}; RQ gradient leak={rq_leak}",
        value_error, THRESHOLD, passed,
        encoder_grad=enc, decoder_grad=dec, rq_grad_leak=rq_leak,
    )


def check_diagnostics():
    codebook = torch.randn(8, 4)
    prior = torch.softmax(torch.randn(8), dim=0)
    sigma2 = 0.5
    got = drqk.overlap_rate(codebook, prior, sigma2)
    distance2 = (codebook[:, None, :] - codebook[None, :, :]).pow(2).sum(-1)
    reference = (prior[:, None] * prior[None, :]
                 * torch.exp(-distance2 / (4.0 * sigma2))).sum()
    keff = drqk.effective_codebook_size(codebook, prior, sigma2)
    value_error = float((got - reference.double()).abs().max())
    keff_error = float((keff - 1.0 / got).abs().max())
    passed = value_error <= 1e-8 and keff_error <= 1e-8
    _add(
        "paper_overlap_and_effective_capacity_unchanged",
        "8 random codewords with a softmax prior, sigma2=0.5",
        "paper Eq. (1): O_pi = sum pi_i pi_j exp(-||c_i-c_j||^2/(4 sigma^2)), "
        "K_eff = 1 / O_pi",
        f"O_pi error={value_error:.3e}; K_eff error={keff_error:.3e}",
        max(value_error, keff_error), 1e-8, passed,
    )


def check_regressions():
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", f"{TREE_REL}/tests", "-q"],
        cwd=REPO, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_drq_continuous_and_kmeans_suite",
        "full candidate test suite from the repository root, including the new "
        "endpoint binding test and the inherited continuous/KMeans/diagnostics tests",
        "all tests pass",
        tail, 0.0, 0.0, passed,
        command=f"{sys.executable} -m pytest {TREE_REL}/tests -q (cwd=repo root)",
    )


def check_isolation():
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT,
         "--", TREE_REL], text=True).strip().splitlines()
    expected = [
        f"{TREE_REL}/train_rqvae.py",
        f"{TREE_REL}/tests/test_drq_checkpoint_binding.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_endpoint_helper_and_new_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only train_rqvae.py's endpoint helper and the new binding test",
        ", ".join(changed),
        0.0, 0.0, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_endpoint_binding()
    check_continuous_stage()
    check_diagnostics()
    check_regressions()
    check_isolation()

    failed = [behavior["name"] for behavior in BEHAVIORS if not behavior["passed"]]
    verdict = "ALIGNED" if not failed else "MISALIGNED"
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "candidate": candidate,
        "reference": {
            "id": "arXiv:2606.01844v1",
            "artifacts": [
                {"path": MD, "sha256": _sha256(REPO / MD)},
                {"path": SOURCES, "sha256": _sha256(REPO / SOURCES)},
            ],
            "equations": "section 4: continuous VAE stage, then frozen-encoder "
                         "per-level residual K-Means; the endpoint checkpoint "
                         "must reproduce the exported SID",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/train_rqvae.py",
            "candidate_lines": "219-261, 451-462",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue707/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{candidate['commit'][:12]}__noconfig__issue707.json"
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
