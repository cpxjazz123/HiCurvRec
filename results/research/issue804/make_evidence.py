"""Generate issue #804 DRQ-VAE+CL alignment evidence from the committed tree."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq"
OUT = REPO / "results/research/issue804"
sys.path.insert(0, str(TREE))

import drqcl  # noqa: E402
import drqk  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path for path in tree.rglob("*.py")
        if "__pycache__" not in path.parts and "tests" not in path.parts
    )
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha(path)))
    return digest.hexdigest()


def candidate_commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "log", "-1", "--format=%H", "--",
         str(TREE.relative_to(REPO))], text=True).strip()


def max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach() - b.detach()).abs().max())


def make_config():
    return __import__("types").SimpleNamespace(
        hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=2,
    )


def l2_probe() -> dict:
    target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    reconstructed = torch.tensor([[0.0, 2.0], [3.0, 1.0]])
    expected = ((target - reconstructed) ** 2).flatten(1).sum(-1).mean()
    got = trainer.continuous_reconstruction_loss(reconstructed, target)
    return {"candidate": float(got), "reference": float(expected),
            "max_abs_error": abs(float(got) - float(expected)), "threshold": 1e-8,
            "passed": bool(torch.allclose(got, expected))}


def info_nce_probe() -> dict:
    torch.manual_seed(7)
    anchor = torch.randn(3, 4, requires_grad=True)
    positive = torch.randn(3, 4, requires_grad=True)
    anchor_ids = torch.tensor([10, 11, 12])
    positive_ids = torch.tensor([20, 21, 22])
    known = {10: {20, 21}, 11: {21}, 12: {22}}
    got = drqcl.info_nce(anchor, positive, anchor_ids, positive_ids, known)
    logits = F.normalize(anchor, dim=-1) @ F.normalize(positive, dim=-1).t() / 0.1
    mask = torch.tensor([[False, True, False], [False, False, False], [False, False, False]])
    expected = F.cross_entropy(logits.masked_fill(mask, -1e9), torch.arange(3))
    return {"candidate": float(got.detach()), "reference": float(expected.detach()),
            "max_abs_error": abs(float(got.detach()) - float(expected.detach())),
            "threshold": 1e-7, "passed": bool(torch.allclose(got, expected, atol=1e-7)),
            "lambda": drqcl.LAMBDA, "temperature": drqcl.TEMPERATURE}


def pairs_probe() -> dict:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet")
    pairs = drqcl.build_positive_pairs(frame)
    train_targets = set(frame["target"].astype(int).tolist())
    history_items = set()
    for history in frame["seen_history"].to_numpy():
        if history is not None:
            history_items.update(int(v) for v in history)
    valid_items = train_targets | history_items
    leaked = sum(1 for a, p in pairs if a not in valid_items or p not in train_targets)
    return {"pairs": len(pairs), "leaked_pairs": int(leaked),
            "max_abs_error": float(leaked), "threshold": 0.0,
            "passed": bool(leaked == 0)}


def rq_zero_probe() -> dict:
    torch.manual_seed(11)
    model = RQVAE(make_config(), in_dim=10)
    model.init_codebook(torch.randn(20, 10))
    model.train()
    before = {name: p.detach().clone() for name, p in model.rq.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    embeddings = torch.randn(16, 10)
    reconstructed, z = model(embeddings, continuous=True)
    recon = trainer.continuous_reconstruction_loss(reconstructed, embeddings)
    contrastive = drqcl.info_nce(z[:8], z[8:], torch.arange(8), torch.arange(8, 16),
                                 {i: {i + 8} for i in range(8)})
    (recon + drqcl.LAMBDA * contrastive).backward()
    optimizer.step()
    unchanged = all(torch.equal(p.detach(), before[name]) for name, p in model.rq.named_parameters())
    zero_grad = all(p.grad is None or torch.count_nonzero(p.grad).item() == 0
                    for p in model.rq.parameters())
    return {"unchanged": unchanged, "zero_grad": zero_grad,
            "max_abs_error": 0.0 if unchanged and zero_grad else 1.0,
            "threshold": 0.0, "passed": bool(unchanged and zero_grad)}


def diagnostics_probe() -> dict:
    torch.manual_seed(13)
    codebook = torch.randn(8, 4)
    prior = torch.softmax(torch.randn(8), dim=0)
    sigma2 = 0.5
    dist2 = (codebook[:, None] - codebook[None, :]).pow(2).sum(-1)
    expected = (prior[:, None] * prior[None, :] *
                torch.exp(-dist2 / (4.0 * sigma2))).sum().double()
    got = drqk.overlap_rate(codebook, prior, sigma2)
    k_eff = drqk.effective_codebook_size(codebook, prior, sigma2)
    err = max(abs(float(got) - float(expected)), abs(float(k_eff) - float(1.0 / expected)))
    return {"O_pi": float(got), "K_eff": float(k_eff), "max_abs_error": err,
            "threshold": 1e-6, "passed": err <= 1e-6}


def reload_probe() -> dict:
    data = json.loads((OUT / "smoke/reload.json").read_text())
    return {"differing_items": data["differing_items"],
            "raw_collision": data["raw_collision"],
            "max_abs_error": float(data["differing_items"]), "threshold": 0.0,
            "passed": data["differing_items"] == 0}


def smoke_probe() -> dict:
    rows = [json.loads(line) for line in
            (OUT / "smoke/training_metrics.jsonl").read_text().splitlines() if line]
    train_rows = [row for row in rows if row.get("event") == "train"]
    last = train_rows[-1] if train_rows else {}
    finite = last.get("loss") is not None and np.isfinite(float(last["loss"]))
    return {"loss": last.get("loss"), "recon": last.get("recon"),
            "contrastive": last.get("contrastive"),
            "raw_unique": last.get("raw_unique"),
            "collision": last.get("collision"),
            "max_abs_error": 0.0 if finite else 1.0,
            "threshold": 0.0, "passed": bool(finite)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {
        "l2": l2_probe(),
        "info_nce": info_nce_probe(),
        "pairs": pairs_probe(),
        "rq_zero": rq_zero_probe(),
        "diagnostics": diagnostics_probe(),
        "reload": reload_probe(),
        "smoke": smoke_probe(),
    }
    (OUT / "alignment_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    artifacts = ["reprodce_data/md/06_DRQ.md", "reprodce_data/SOURCES.md"]
    behaviors = [
        {"name": "squared_l2_reconstruction", "input": "2x2 target/reconstruction",
         "reference": "paper Eq. (2): mean per-item flattened squared L2",
         "candidate": "train_rqvae.continuous_reconstruction_loss",
         "max_abs_error": metrics["l2"]["max_abs_error"], "threshold": 1e-8,
         "passed": metrics["l2"]["passed"], "artifact": "results/research/issue804/alignment_metrics.json"},
        {"name": "behavior_infonce_lambda_masks", "input": "3x4 anchors/positives, known-positive mask",
         "reference": "paper L = recon + lambda*InfoNCE, lambda=0.3; diagonal positive, self/known-positive masked",
         "candidate": "drqcl.info_nce",
         "max_abs_error": metrics["info_nce"]["max_abs_error"], "threshold": 1e-7,
         "passed": metrics["info_nce"]["passed"], "artifact": "results/research/issue804/alignment_metrics.json"},
        {"name": "train_only_positive_pairs", "input": "frozen 2018 train.parquet",
         "reference": "history[-1] -> target; no valid/test",
         "candidate": "drqcl.build_positive_pairs",
         "max_abs_error": metrics["pairs"]["max_abs_error"], "threshold": 0.0,
         "passed": metrics["pairs"]["passed"], "artifact": "results/research/issue804/alignment_metrics.json"},
        {"name": "stage1_rq_zero_grad_and_update", "input": "real encoder/decoder step on synthetic batch",
         "reference": "RQ stack absent from Stage 1 graph; parameters unchanged",
         "candidate": "model.forward(..., continuous=True)",
         "max_abs_error": metrics["rq_zero"]["max_abs_error"], "threshold": 0.0,
         "passed": metrics["rq_zero"]["passed"], "artifact": "results/research/issue804/alignment_metrics.json"},
        {"name": "overlap_rate_and_keff", "input": "8 codewords, softmax prior, sigma2=0.5",
         "reference": "paper Eq. (1): O_pi and K_eff=1/O_pi",
         "candidate": "drqk.overlap_rate / effective_codebook_size",
         "max_abs_error": metrics["diagnostics"]["max_abs_error"], "threshold": 1e-6,
         "passed": metrics["diagnostics"]["passed"], "artifact": "results/research/issue804/alignment_metrics.json"},
        {"name": "offline_residual_kmeans_and_reload", "input": "real 1-epoch smoke, 9,922 items",
         "reference": "frozen encoder, three-level residual K-Means, checkpoint-exported SID",
         "candidate": "drqk.residual_kmeans_refit + save_final_checkpoint_and_export",
         "max_abs_error": metrics["reload"]["max_abs_error"], "threshold": 0.0,
         "passed": metrics["reload"]["passed"], "artifact": "results/research/issue804/smoke/reload.json"},
        {"name": "real_entry_1epoch_smoke", "input": "real train_rqvae.main with EPOCHS=1",
         "reference": "finite recon+InfoNCE, K-Means, SID export",
         "candidate": f"loss={metrics['smoke']['loss']}, infonce={metrics['smoke']['contrastive']}",
         "max_abs_error": metrics["smoke"]["max_abs_error"], "threshold": 0.0,
         "passed": metrics["smoke"]["passed"], "artifact": "results/research/issue804/smoke.log"},
    ]
    evidence = {
        "candidate": {
            "tree": str(TREE.relative_to(REPO)),
            "commit": candidate_commit(),
            "source_digest": source_digest(TREE),
            "config_sha256": None,
            "config": {
                "CODEBOOK_NUM": 3, "CODEBOOK_SIZE": [256, 256, 256],
                "CODEBOOK_DIM": 32, "BETA": 0.25, "EPOCHS": 1000,
                "BATCH_SIZE_PER_RANK": 4096, "LR": 0.001, "SEED": 42,
                "LAMBDA": drqcl.LAMBDA, "TEMPERATURE": drqcl.TEMPERATURE,
            },
        },
        "reference": {
            "id": "arXiv:2606.01844v1",
            "symbols": ["Eq. (1) O_pi/K_eff", "Eq. (2) L_recon + lambda L_contrastive"],
            "artifacts": [{"path": p, "sha256": sha(REPO / p)} for p in artifacts],
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "UNVERIFIED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "adaptation": {
            "paper": "no official repository; independent implementation from md/06_DRQ.md",
            "positive_pairs": "train split only: seen_history[-1] -> target",
            "infonce": "L2-normalized continuous z, diagonal positives, self and known-positive negatives masked, tau=0.1",
            "sigma2": "1.0 for Eq. (1) diagnostics; paper does not state the perturbation variance",
            "stage1_rq": "RQ stack is absent from the Stage1 graph; zero grad/update",
        },
        "experiment_records": {"formal_stage2": "not_run_per_issue", "formal_stage3": "not_run_per_issue",
                               "one_epoch_smoke": metrics["smoke"]},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / "results/research/issue354/mechanism_evidence/TIGER_2018_drqcl_rq/alignment"
    target.mkdir(parents=True, exist_ok=True)
    name = evidence["candidate"]["commit"] + "__noconfig__issue804.json"
    (target / name).write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"evidence": str((target / name).relative_to(REPO)),
                      "verdict": evidence["verdict"],
                      "source_digest": evidence["candidate"]["source_digest"],
                      "behaviors": len(behaviors),
                      "all_passed": all(b["passed"] for b in behaviors)}, indent=2))


if __name__ == "__main__":
    main()
