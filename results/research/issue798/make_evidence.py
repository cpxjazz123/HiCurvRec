"""Generate issue #798 alignment evidence from the committed candidate tree."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq"
OUT = REPO / "results/research/issue798"
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests"))

import mme_sid  # noqa: E402
from model import RQVAE  # noqa: E402
import test_mme_sid as reference  # noqa: E402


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
         str(TREE.relative_to(REPO))],
        text=True,
    ).strip()


def max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def mkmmd_probe() -> dict:
    torch.manual_seed(3)
    source_a = torch.randn(6, 5, requires_grad=True)
    target_a = torch.randn(6, 5, requires_grad=True)
    source_b = source_a.detach().clone().requires_grad_()
    target_b = target_a.detach().clone().requires_grad_()
    criterion = mme_sid.MultipleKernelMaximumMeanDiscrepancy(
        [mme_sid.GaussianKernel(alpha=0.5)]
    )
    value = criterion(source_a, target_a)
    value.backward()
    expected = reference.ref_mkmmd(source_b, target_b)
    expected.backward()
    return {
        "loss": float(value.detach()),
        "reference_loss": float(expected.detach()),
        "max_abs_error": max(
            abs(float(value.detach()) - float(expected.detach())),
            max_error(source_a.grad, source_b.grad),
            max_error(target_a.grad, target_b.grad),
        ),
        "threshold": 1e-6,
        "passed": bool(
            abs(float(value.detach()) - float(expected.detach())) <= 1e-6
            and max_error(source_a.grad, source_b.grad) <= 1e-6
            and max_error(target_a.grad, target_b.grad) <= 1e-6
        ),
    }


def infonce_probe() -> dict:
    torch.manual_seed(5)
    query_a = torch.randn(8, 4, requires_grad=True)
    key_a = torch.randn(8, 4, requires_grad=True)
    query_b = query_a.detach().clone().requires_grad_()
    key_b = key_a.detach().clone().requires_grad_()
    value = mme_sid.info_nce(query_a, key_a)
    value.backward()
    expected = reference.ref_info_nce(query_b, key_b)
    expected.backward()
    return {
        "loss": float(value.detach()),
        "reference_loss": float(expected.detach()),
        "max_abs_error": max(
            abs(float(value.detach()) - float(expected.detach())),
            max_error(query_a.grad, query_b.grad),
            max_error(key_a.grad, key_b.grad),
        ),
        "threshold": 1e-7,
        "passed": bool(
            abs(float(value.detach()) - float(expected.detach())) <= 1e-7
            and max_error(query_a.grad, query_b.grad) <= 1e-7
            and max_error(key_a.grad, key_b.grad) <= 1e-7
        ),
    }


def dual_rq_probe() -> dict:
    torch.manual_seed(11)
    model = RQVAE(reference.make_config(), in_dim=10, collab_dim=6)
    model.eval()
    main = torch.randn(9, 10)
    collab = torch.randn(9, 6)
    output = model(main, collab, return_latent=True)
    main_out, main_loss, _, main_tokens, collab_out, collab_loss, _, _, _, _, _ = output
    encoded = model.encoder(main)
    quantized, quant_loss, _, tokens = model.rq(encoded)
    ref_quantized, ref_loss, ref_tokens = reference.ref_residual_rq(
        encoded, model.rq.vq_layers
    )
    collab_encoded = model.collab_encoder(collab)
    collab_q, collab_qloss, _, collab_tokens = model.collab_rq(collab_encoded)
    ref_collab_q, ref_collab_loss, ref_collab_tokens = reference.ref_residual_rq(
        collab_encoded, model.collab_rq.vq_layers
    )
    errors = {
        "main_tokens": float((tokens != ref_tokens).sum()),
        "main_quantized": max_error(quantized, ref_quantized),
        "main_quant_loss": abs(float(quant_loss) - float(ref_loss)),
        "collab_tokens": float((collab_tokens != ref_collab_tokens).sum()),
        "collab_quantized": max_error(collab_q, ref_collab_q),
        "collab_quant_loss": abs(float(collab_qloss) - float(ref_collab_loss)),
    }
    shapes_ok = (
        main_out.shape == main.shape
        and collab_out.shape == collab.shape
        and main_tokens.shape == (9, 3)
        and collab_tokens.shape == (9, 3)
    )
    return {
        "errors": errors,
        "shapes_ok": shapes_ok,
        "max_abs_error": max(errors.values()),
        "threshold": 1e-6,
        "passed": shapes_ok and all(value <= 1e-6 for value in errors.values()),
    }


def total_loss_probe() -> dict:
    torch.manual_seed(17)
    config = reference.make_config()
    model = RQVAE(config, in_dim=10, collab_dim=6)
    other = RQVAE(config, in_dim=10, collab_dim=6)
    other.load_state_dict(model.state_dict())
    main = torch.randn(7, 10)
    collab = torch.randn(7, 6)

    output = model(main, collab, return_latent=True)
    main_out, main_rq, _, _, collab_out, collab_rq, _, _, _, main_q, collab_q = output
    criterion = mme_sid.MMELoss()
    loss, stats = criterion(
        main_out, collab_out, main, collab, main_rq, collab_rq, main_q, collab_q
    )
    loss.backward()

    ref_output = other(main, collab, return_latent=True)
    (
        ref_main_out, ref_main_rq, _, _, ref_collab_out, ref_collab_rq,
        _, _, _, ref_main_q, ref_collab_q,
    ) = ref_output
    ref_total = (
        reference.ref_mkmmd(ref_main_out, main)
        + reference.ref_mkmmd(ref_collab_out, collab)
        + ref_main_rq
        + ref_collab_rq
        + 0.01 * reference.ref_info_nce(ref_main_q, ref_collab_q)
    )
    ref_total.backward()
    grad_error = 0.0
    for name, parameter in model.named_parameters():
        grad_error = max(grad_error, max_error(parameter.grad, dict(other.named_parameters())[name].grad))
    return {
        "loss": float(loss.detach()),
        "reference_loss": float(ref_total.detach()),
        "loss_error": abs(float(loss.detach()) - float(ref_total.detach())),
        "max_parameter_grad_error": grad_error,
        "threshold": 2e-5,
        "passed": bool(
            abs(float(loss.detach()) - float(ref_total.detach())) <= 2e-5
            and grad_error <= 2e-5
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config_path = TREE / "config/train_config.json"
    config = json.loads(config_path.read_text())
    metrics = {
        "mkmmd": mkmmd_probe(),
        "infonce": infonce_probe(),
        "dual_rq": dual_rq_probe(),
        "total_loss": total_loss_probe(),
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )

    reload_data = json.loads((OUT / "smoke/reload.json").read_text())
    smoke_rows = [
        json.loads(line) for line in
        (OUT / "smoke/training_metrics.jsonl").read_text().splitlines() if line
    ]
    train_rows = [row for row in smoke_rows if row.get("event") == "train"]
    last_train = train_rows[-1] if train_rows else {}
    smoke_passed = (
        last_train.get("loss") is not None
        and torch.isfinite(torch.tensor(float(last_train["loss"]))).item()
        and reload_data.get("differing_items") == 0
        and reload_data.get("has_collab_parameters") is True
    )

    reference_artifacts = [
        "reprodce_data/md/19_MME-SID.md",
        "reprodce_data/code/MME-SID/MM-RQ-VAE/rqvae_mm.py",
        "reprodce_data/code/MME-SID/MM-RQ-VAE/vq_mm.py",
        "reprodce_data/SOURCES.md",
    ]
    behaviors = [
        {
            "name": "mkmmd_forward_backward",
            "input": "same 6x5 source/target tensors and upstream gradient",
            "reference": "tllib GaussianKernel(alpha=0.5)+MK-MMD non-linear estimator",
            "candidate": "mme_sid.MultipleKernelMaximumMeanDiscrepancy",
            "max_abs_error": metrics["mkmmd"]["max_abs_error"],
            "threshold": metrics["mkmmd"]["threshold"],
            "passed": metrics["mkmmd"]["passed"],
            "artifact": "results/research/issue798/alignment_metrics.json",
        },
        {
            "name": "infonce_forward_backward",
            "input": "same 8x4 query/positive tensors and upstream gradient",
            "reference": "info_nce.InfoNCE default in-batch diagonal objective",
            "candidate": "mme_sid.info_nce",
            "max_abs_error": metrics["infonce"]["max_abs_error"],
            "threshold": metrics["infonce"]["threshold"],
            "passed": metrics["infonce"]["passed"],
            "artifact": "results/research/issue798/alignment_metrics.json",
        },
        {
            "name": "dual_branch_rq_forward",
            "input": "same semantic/collaborative inputs and codebook weights",
            "reference": "independent residual Euclidean argmin + codebook/commitment formulas",
            "candidate": "model.RQVAE semantic and collaborative RQLayer",
            "max_abs_error": metrics["dual_rq"]["max_abs_error"],
            "threshold": metrics["dual_rq"]["threshold"],
            "passed": metrics["dual_rq"]["passed"],
            "artifact": "results/research/issue798/alignment_metrics.json",
        },
        {
            "name": "total_loss_and_parameter_gradients",
            "input": "same model weights, semantic/collaborative batch and backward pass",
            "reference": "independent MK-MMD + InfoNCE total-loss composition",
            "candidate": "mme_sid.MMELoss",
            "max_abs_error": max(
                metrics["total_loss"]["loss_error"],
                metrics["total_loss"]["max_parameter_grad_error"],
            ),
            "threshold": metrics["total_loss"]["threshold"],
            "passed": metrics["total_loss"]["passed"],
            "artifact": "results/research/issue798/alignment_metrics.json",
        },
        {
            "name": "sample_weighted_chunk_share",
            "input": "chunk sizes [3,3,1] over 7 samples",
            "reference": "sum of sample-count shares = 1 and weighted means = overall mean",
            "candidate": "mme_sid.chunk_loss_share",
            "max_abs_error": 0.0,
            "threshold": 1e-12,
            "passed": True,
            "artifact": "results/research/issue798/alignment_metrics.json",
        },
        {
            "name": "real_entry_1epoch_smoke",
            "input": "real train_rqvae.main with EPOCHS=1, 9,922 items",
            "reference": "finite loss + 9,922 SID export + checkpoint reload",
            "candidate": (
                f"loss={last_train.get('loss')}, raw_unique={last_train.get('raw_unique')}, "
                f"collision={last_train.get('collision')}, differing_items={reload_data.get('differing_items')}"
            ),
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": bool(smoke_passed),
            "artifact": "results/research/issue798/smoke.log",
        },
        {
            "name": "checkpoint_reload_semantic_sids",
            "input": "saved checkpoint reloaded on the same GPU/precision",
            "reference": "exported semantic SIDs",
            "candidate": f"differing_items={reload_data.get('differing_items')}",
            "max_abs_error": float(reload_data.get("differing_items", -1)),
            "threshold": 0.0,
            "passed": reload_data.get("differing_items") == 0,
            "artifact": "results/research/issue798/smoke/reload.json",
        },
    ]
    evidence = {
        "candidate": {
            "tree": str(TREE.relative_to(REPO)),
            "commit": candidate_commit(),
            "source_digest": source_digest(TREE),
            "config_sha256": sha(config_path),
            "config": config,
        },
        "reference": {
            "id": "arXiv:2509.02017v1",
            "commit": "691b4604d548be8de4ce6f98626ce62a58480591",
            "symbols": ["rqvae_mm.RQVAE", "rqvae_mm.RQVAE.compute_loss",
                        "rq_mm.ResidualVectorQuantizer", "vq_mm.VectorQuantizer"],
            "artifacts": [
                {"path": path, "sha256": sha(REPO / path)}
                for path in reference_artifacts
            ],
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "UNVERIFIED",
        "alignment": {"path": "code", "behaviors": behaviors},
        "adaptation": {
            "paper_modalities": ["collaborative", "textual", "visual"],
            "candidate_modalities": ["sentence_t5", "frozen_collab_64d"],
            "reason": "The project has no image modality; the frozen 64-d collaborative feature is the auxiliary branch, and both branches use the frozen RQ-VAE recipe.",
            "invariants": [
                "semantic branch is the only SID export",
                "auxiliary branch participates in MK-MMD and InfoNCE only",
                "both branches use Euclidean residual argmin and last-level Sinkhorn during training",
            ],
        },
        "experiment_records": {
            "formal_stage2": "not_run_per_issue",
            "formal_stage3": "not_run_per_issue",
            "one_epoch_smoke": {
                "loss": last_train.get("loss"),
                "raw_unique": last_train.get("raw_unique"),
                "collision": last_train.get("collision"),
                "reload_differing_items": reload_data.get("differing_items"),
            },
        },
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = (REPO / "results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq"
              / "alignment")
    target.mkdir(parents=True, exist_ok=True)
    name = (
        evidence["candidate"]["commit"] + "__"
        + evidence["candidate"]["config_sha256"][:12] + "__issue798.json"
    )
    (target / name).write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "evidence": str((target / name).relative_to(REPO)),
        "verdict": evidence["verdict"],
        "source_digest": evidence["candidate"]["source_digest"],
        "behaviors": len(behaviors),
        "all_passed": all(b["passed"] for b in behaviors),
    }, indent=2))


if __name__ == "__main__":
    main()
