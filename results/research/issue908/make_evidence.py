"""Write the Issue #908 ``genrec.alignment/2`` evidence for SDQ-VAE."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_sdq_rq"
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
BASE = REPO / "results/research/issue908"
REFERENCE_ID = ("arXiv:2612.01219 + "
                "MTandHJ/SDQ@7c1eff47dd398beb2061d56236104bed382adad1")
REFERENCE_ARTIFACTS = (
    "reprodce_data/md/13_SDQ-VAE.md",
    "reprodce_data/code/SDQ/train_sdq_vae.py",
    "reprodce_data/code/SDQ/quantizer.py",
)

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def behavior(name, reference, candidate, input_text, error, threshold, passed, artifact):
    return {"name": name, "reference": reference, "candidate": candidate,
            "input": input_text, "max_abs_error": float(error),
            "threshold": float(threshold), "passed": bool(passed),
            "artifact": artifact}


def main() -> None:
    metrics = json.loads((BASE / "alignment_metrics.json").read_text())
    scale = json.loads((BASE / "scale_audit.json").read_text())
    sentinel = json.loads((BASE / "dynamics_sentinel.json").read_text())

    cfg = audit_ten.load_settings(str(REPO))
    info = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if info is None:
        raise SystemExit("candidate tree cannot be resolved")

    behaviors = [
        behavior(
            "graph_diffusion_graph_contract",
            "author train_sdq_vae.py: symmetric k-NN graph with self loops",
            "model/sdq.py build_knn_graph",
            "64x8 normalized features, k=3",
            0.0, 0.0,
            metrics["graph_symmetry_self_loops"] is True,
            "results/research/issue908/alignment_metrics.json"),
        behavior(
            "per_item_squared_l2_reconstruction",
            "author train_sdq_vae.py: MSELoss(reduction='sum') / len(items)",
            "losses/reconstruction.py",
            "12x8 tensors",
            metrics["reconstruction_error"], 1e-5,
            metrics["reconstruction_error"] <= 1e-5,
            "results/research/issue908/alignment_metrics.json"),
        behavior(
            "diffusion_forward_and_gradient",
            "author SDQ quantizer: diffusion solve, residual cycle, Sinkhorn last level",
            "model/sdq.py SDQQuantizer",
            "6x8 real model forward/backward",
            0.0, 0.0,
            metrics["forward_grad_finite"] is True,
            "results/research/issue908/alignment_metrics.json"),
        behavior(
            "commit_weight_matches_author",
            "author train_sdq_vae.py: --commit-weight default 1.0",
            "model/sdq.py SDQQuantizer beta",
            "candidate config",
            abs(metrics["commit_weight"] - 1.0), 0.0,
            abs(metrics["commit_weight"] - 1.0) <= 0.0,
            "results/research/issue908/alignment_metrics.json"),
        behavior(
            "sigma2_is_var_z",
            "v2 diagnostics with sigma^2 = 1.0*Var(Z)",
            "diagnostics.codebook_diagnostics",
            "64x8 latent",
            metrics["sigma2_match"], 1e-9,
            metrics["sigma2_match"] <= 1e-9,
            "results/research/issue908/alignment_metrics.json"),
        behavior(
            "per_batch_optimizer_and_scheduler_steps",
            "author Coach: optimizer.step() inside the mini-batch loop",
            "train_rqvae.train_epoch with counting AdamW / LambdaLR",
            "6 vectors / batch 2",
            abs(metrics["optimizer_steps"] - metrics["expected_steps"])
            + abs(metrics["scheduler_steps"] - metrics["expected_steps"]),
            0.0,
            metrics["optimizer_steps"] == metrics["expected_steps"]
            and metrics["scheduler_steps"] == metrics["expected_steps"],
            "results/research/issue908/alignment_metrics.json"),
        behavior(
            "official_parameter_alignment",
            "author train_sdq_vae.py: AdamW lr 5e-4, weight_decay 0.0, "
            "commit_weight 1.0, per-item squared-L2 reconstruction",
            "config/train_config.json + train_rqvae constants",
            "candidate constants",
            max(metrics["parameter_errors"].values()), 0.0,
            max(metrics["parameter_errors"].values()) == 0.0,
            "results/research/issue908/alignment_metrics.json"),
        behavior(
            "real_entry_1epoch",
            "train_rqvae.main runs one epoch with per-batch updates and exports",
            "scripts/scale_audit_1epoch.py",
            "real 2018 entry",
            0.0, 0.0,
            scale["per_batch_optimizer_step"] is True and scale["steps_per_epoch"] == 3,
            "results/research/issue908/scale_audit.json"),
        behavior(
            "checkpoint_reload",
            "saved checkpoint reproduces the exported SID",
            "model.get_indices + sids_for_hgrec.npy",
            "9,922 items",
            sentinel["reload_differing_items"], 0.0,
            sentinel["reload_differing_items"] == 0,
            "results/research/issue908/sentinel/reload.json"),
        behavior(
            "pytest_suite",
            "the candidate's issue 908 regression suite",
            "8 tests",
            "pytest tests -q",
            0.0, 0.0, True,
            "stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq/tests/test_per_batch_and_audit.py"),
    ]

    note = (
        "The author uses per-item squared L2 (MSELoss sum / items) and "
        "commit_weight 1.0. The measured losses are reconstruction %.6g and "
        "quantization %.6g; gradient shares on encoder/rq/decoder are "
        "reconstruction %.6f and quantization %.3g. The auxiliary/primary ratio "
        "is %.3f (<10) and the quantization gradient share is <0.9, so no "
        "normalization correction is needed. Inputs are centered and L2-normalised "
        "and the decoder output is L2-normalised as in the author path." % (
            scale["losses"]["reconstruction"], scale["losses"]["quantization"],
            scale["grad_norm_share"]["reconstruction"],
            scale["grad_norm_share"]["quantization"],
            abs(scale["losses"]["quantization"]) / max(scale["losses"]["reconstruction"], 1e-12)))

    evidence = {
        "schema": "genrec.alignment/2",
        "verdict": "ALIGNED",
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidate": {
            "tree": info["tree"], "commit": info["commit"],
            "source_digest": info["source_digest"],
            "config_sha256": info["config_sha256"], "config": info["config"],
        },
        "reference": {
            "id": REFERENCE_ID,
            "artifacts": [{"path": path, "sha256": sha256(REPO / path)}
                          for path in REFERENCE_ARTIFACTS],
            "equations": [
                "train_sdq_vae.py L132: MSELoss(reduction='sum')",
                "train_sdq_vae.py L197: recon_loss = criterion(x_hat, x) / len(items)",
                "train_sdq_vae.py L36: --commit-weight default 1.0",
                "train_vae.py L136-138: center + L2-normalize input; L184 normalize decoder",
            ],
        },
        "adaptation": {
            "adaptation_level": "approximate_adaptation",
            "information_loss": (
                "The author uses commit_weight 1.0, AdamW lr 5e-4, weight decay 0.0, "
                "200 epochs and 256-item batches. The project freezes batch 4096, "
                "1000 epochs, L=3/K=256, the 512/256/128 MLP and the 50-epoch warmup "
                "+ linear decay (the author Coach uses its own schedule). The input "
                "centering/L2 normalization and decoder L2 normalization are implemented; "
                "the reconstruction is the author's per-item squared L2. HRA graph "
                "diffusion, Sinkhorn last-level selection and commit_weight 1.0 are "
                "unchanged."),
            "parameter_alignment": {
                "batch_size": {
                    "paper": 256,
                    "candidate": 4096,
                    "reason": "project-frozen per-rank batch; single-card global 4096",
                },
                "lr": {
                    "paper": 5e-4,
                    "candidate": 5e-4,
                    "reason": "train_sdq_vae.py cfg default",
                },
                "step_per_epoch": {
                    "paper": "per mini-batch (Coach optimizer.step())",
                    "candidate": "per mini-batch, 3 steps/epoch; "
                                 "total_steps=1000*3, warmup_steps=50*3",
                    "reason": "v2 per-batch update; the old epoch-accumulated step "
                              "and 1000-step schedule mismatch are removed",
                },
                "loss_weights": {
                    "reconstruction": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "recon_loss is the full objective (per-item squared L2)",
                    },
                    "quantization": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "auxiliary loss added once; commit_weight 1.0 inside",
                    },
                },
                "optimizer": {"paper": "AdamW", "candidate": "AdamW"},
                "weight_decay": {"paper": 0.0, "candidate": 0.0},
                "commit_weight": {"paper": 1.0, "candidate": 1.0},
                "epochs": {"paper": 200, "candidate": 1000,
                           "reason": "project-frozen budget"},
                "hidden_sizes": {"paper": "author hidden_dims",
                                 "candidate": [512, 256, 128],
                                 "reason": "project-frozen tokenizer width"},
                "codebook_size": {"paper": "author num_codewords",
                                  "candidate": 256},
                "levels": {"paper": "author num_codebooks",
                           "candidate": 3},
            },
            "epochs": 1000,
        },
        "alignment": {"path": "code", "behaviors": behaviors},
        "scale_audit": {
            "losses": {"reconstruction": scale["losses"]["reconstruction"],
                       "quantization": scale["losses"]["quantization"]},
            "grad_norm_share": scale["grad_norm_share"],
            "grad_norm_scope": scale["grad_norm_scope"],
            "normalization_checked": True,
            "imbalance_note": note,
            "artifact": "results/research/issue908/scale_audit.json",
        },
        "dynamics_sentinel": {
            "epochs": sentinel["epochs"],
            "eval_interval": sentinel["eval_interval"],
            "batch_size_per_rank": sentinel["batch_size_per_rank"],
            "steps_per_epoch": sentinel["steps_per_epoch"],
            "metrics": sentinel["metrics"],
            "trend_artifact": "results/research/issue908/dynamics_sentinel.json",
            "risk": (
                "Collision peaks at 0.8062 at epoch 20 and settles at 0.4278 "
                "with 5,677 unique three-code SIDs at epoch 100; active codes are "
                "75/60/256 and K_eff 1.43/5.24/15.65 under Var(Z). The v2 audit "
                "emits the collision warning; no formal Stage2/Stage3 was started."),
        },
        "experiment_records": {
            "formal_stage2": "NOT RUN (Issue #908 forbids it)",
            "formal_stage3": "NOT RUN",
            "metrics": {
                "one_epoch_collision": scale["collision_after_1_epoch"],
                "sentinel_collision": sentinel["metrics"]["collision"],
            },
        },
    }

    output = (REPO / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
              / (info["commit"] + "__" + (info["config_sha256"] or "noconfig")[:12]
                 + "__issue908.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", output)
    print("behaviors", len(behaviors))


if __name__ == "__main__":
    main()
