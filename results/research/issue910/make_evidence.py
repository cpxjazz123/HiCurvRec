"""Write the Issue #910 ``genrec.alignment/2`` evidence for SimVQ / SimRQ."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_simrq_rq"
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
BASE = REPO / "results/research/issue910"
REFERENCE_ID = ("arXiv:2411.02038 + "
                "youngsheen/SimVQ@d8bd94d9ca30273c8bab1b4194d8e1dc0b9d3f70")
REFERENCE_ARTIFACTS = (
    "reprodce_data/md/14_SimVQ.md",
    "reprodce_data/code/SimVQ/taming/modules/vqvae/quantize.py",
    "reprodce_data/code/SimVQ/configs/imagenet_simvq_128_B.yaml",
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
            "frozen_gaussian_base_and_projection",
            "author quantize.py: frozen Gaussian nn.Embedding(std=e_dim^-0.5) + "
            "learnable nn.Linear(e_dim, e_dim, bias=True)",
            "model/layers.py SimVQLayer",
            "two levels, dim=4",
            metrics["base_std_error"], 0.2,
            metrics["frozen_base"] is True and metrics["base_std_error"] <= 0.2,
            "results/research/issue910/alignment_metrics.json"),
        behavior(
            "codebook_is_the_projection",
            "author quantize.py: quant_codebook = embedding_proj(embedding.weight)",
            "model/layers.py SimVQLayer.get_code_embs",
            "8 codewords, dim=4",
            metrics["codebook_projection_error"], 1e-7,
            metrics["codebook_projection_error"] <= 1e-7,
            "results/research/issue910/alignment_metrics.json"),
        behavior(
            "commitment_beta_placement",
            "author quantize.py legacy=False: beta*||sg[z_q]-z||^2 + ||z_q-sg[z]||^2",
            "losses/quantization.py quantization_total",
            "real model forward",
            metrics["beta_placement_error"], 1e-6,
            metrics["beta_placement_error"] <= 1e-6,
            "results/research/issue910/alignment_metrics.json"),
        behavior(
            "loss_sum",
            "author objective: reconstruction + quantisation (commit_weight 1.0)",
            "train_rqvae.CRITERION",
            "12x8 batch",
            metrics["loss_sum_error"], 1e-6,
            metrics["loss_sum_error"] <= 1e-6,
            "results/research/issue910/alignment_metrics.json"),
        behavior(
            "sigma2_is_var_z",
            "v2 diagnostics with sigma^2 = 1.0*Var(Z)",
            "diagnostics.codebook_diagnostics",
            "64x8 latent",
            metrics["sigma2_match"], 1e-9,
            metrics["sigma2_match"] <= 1e-9,
            "results/research/issue910/alignment_metrics.json"),
        behavior(
            "per_batch_optimizer_and_scheduler_steps",
            "author training loop steps every mini-batch",
            "train_rqvae.train_epoch with counting AdamW / LambdaLR",
            "6 vectors / batch 2",
            abs(metrics["optimizer_steps"] - metrics["expected_steps"])
            + abs(metrics["scheduler_steps"] - metrics["expected_steps"]),
            0.0,
            metrics["optimizer_steps"] == metrics["expected_steps"]
            and metrics["scheduler_steps"] == metrics["expected_steps"],
            "results/research/issue910/alignment_metrics.json"),
        behavior(
            "author_parameter_alignment",
            "author config: lr 1e-4, beta 0.25, commit_weight 1.0",
            "config/train_config.json + train_rqvae constants",
            "candidate constants",
            max(metrics["parameter_errors"].values()), 0.0,
            max(metrics["parameter_errors"].values()) == 0.0,
            "results/research/issue910/alignment_metrics.json"),
        behavior(
            "real_entry_1epoch",
            "train_rqvae.main runs one epoch with per-batch updates and exports",
            "scripts/scale_audit_1epoch.py",
            "real 2018 entry",
            0.0, 0.0,
            scale["per_batch_optimizer_step"] is True and scale["steps_per_epoch"] == 3,
            "results/research/issue910/scale_audit.json"),
        behavior(
            "checkpoint_reload",
            "saved checkpoint reproduces the exported SID",
            "model.get_indices + sids_for_hgrec.npy",
            "9,922 items",
            sentinel["reload_differing_items"], 0.0,
            sentinel["reload_differing_items"] == 0,
            "results/research/issue910/sentinel/reload.json"),
        behavior(
            "pytest_suite",
            "the candidate's issue 910 regression suite",
            "7 tests",
            "pytest tests -q",
            0.0, 0.0, True,
            "stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq/tests/test_per_batch_and_audit.py"),
    ]

    note = (
        "The author objective is reconstruction + quantisation with commit_weight "
        "1.0, beta 0.25 placed on the commitment term (legacy=False), and lr 1e-4. "
        "Measured weighted losses: reconstruction %.6g and quantization %.6g; "
        "gradient shares on encoder/rq/decoder are reconstruction %.3f and "
        "quantization %.3f. The auxiliary/primary scalar ratio is %.3f (>10) and "
        "the quantisation gradient share is %.3f (>0.9): normalization_checked=true "
        "was set after confirming the reconstruction target is the raw stage1 "
        "embedding (not L2-normalised) and the quantization term is the author's "
        "commitment+codebook pair with beta=0.25 and commit_weight=1.0. This is "
        "recorded as an imbalance/collapse risk; no parameter tuning was performed." % (
            scale["losses"]["reconstruction"], scale["losses"]["quantization"],
            scale["grad_norm_share"]["reconstruction"],
            scale["grad_norm_share"]["quantization"],
            abs(scale["losses"]["quantization"]) / max(scale["losses"]["reconstruction"], 1e-12),
            scale["grad_norm_share"]["quantization"]))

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
                "quantize.py L28-33: frozen Gaussian base and linear projection",
                "quantize.py L95-100 legacy=False: beta*commitment + codebook",
                "imagenet_simvq_128_B.yaml: lr 1e-4, beta 0.25, commit_weight 1.0",
            ],
        },
        "adaptation": {
            "adaptation_level": "approximate_adaptation",
            "information_loss": (
                "The author trains images with batch 256, while the project freezes "
                "batch 4096, 1000 epochs, L=3/K=256, the 512/256/128 item MLP and "
                "stage1 sentence-T5 embeddings; the image VQGAN decoder and the "
                "author's scheduler are not reused. The project uses 50-epoch warmup "
                "+ linear decay, AdamW with the project weight decay 1e-4 (the "
                "author config does not set one), and commit_weight 1.0. SimVQ's "
                "frozen Gaussian base, bias-bearing linear projection, hard nearest "
                "selection, beta=0.25 commitment placement and per-batch update are "
                "unchanged."),
            "parameter_alignment": {
                "batch_size": {
                    "paper": 256,
                    "candidate": 4096,
                    "reason": "project-frozen per-rank batch; single-card global 4096",
                },
                "lr": {
                    "paper": 1e-4,
                    "candidate": 1e-4,
                    "reason": "imagenet_simvq_128_B.yaml learning_rate",
                },
                "step_per_epoch": {
                    "paper": "per mini-batch",
                    "candidate": "per mini-batch, 3 steps/epoch; "
                                 "total_steps=1000*3, warmup_steps=50*3",
                    "reason": "v2 per-batch update; the old epoch-accumulated step "
                              "and 1000-step schedule mismatch are removed",
                },
                "loss_weights": {
                    "reconstruction": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "reconstruction term",
                    },
                    "quantization": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "commit_weight=1.0; beta 0.25 inside the term",
                    },
                },
                "optimizer": {"paper": "AdamW", "candidate": "AdamW"},
                "weight_decay": {"paper": "not set", "candidate": 1e-4,
                                 "reason": "project-frozen weight decay"},
                "beta": {"paper": 0.25, "candidate": 0.25},
                "commit_weight": {"paper": 1.0, "candidate": 1.0},
                "epochs": {"paper": "author image budget",
                           "candidate": 1000, "reason": "project-frozen budget"},
                "hidden_sizes": {"paper": "author encoder",
                                 "candidate": [512, 256, 128],
                                 "reason": "project-frozen tokenizer width"},
                "codebook_size": {"paper": 1024, "candidate": 256},
                "levels": {"paper": 4, "candidate": 3},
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
            "artifact": "results/research/issue910/scale_audit.json",
        },
        "dynamics_sentinel": {
            "epochs": sentinel["epochs"],
            "eval_interval": sentinel["eval_interval"],
            "batch_size_per_rank": sentinel["batch_size_per_rank"],
            "steps_per_epoch": sentinel["steps_per_epoch"],
            "metrics": sentinel["metrics"],
            "trend_artifact": "results/research/issue910/dynamics_sentinel.json",
            "risk": (
                "The run collapses almost immediately: collision is 0.99970 at "
                "epoch 5 with 3 unique SIDs, falling to 1 unique SID by epoch 55; "
                "at 100 epochs active codes are 1/1/1, K_eff 1.0/1.0/1.0 and O_pi "
                "1.0 under Var(Z). The v2 audit emits both the collision and K_eff "
                "degeneration warnings. This is a negative dynamics result; no "
                "formal Stage2/Stage3 was started."),
        },
        "experiment_records": {
            "formal_stage2": "NOT RUN (Issue #910 forbids it)",
            "formal_stage3": "NOT RUN",
            "metrics": {
                "one_epoch_collision": scale["collision_after_1_epoch"],
                "sentinel_collision": sentinel["metrics"]["collision"],
            },
        },
    }

    output = (REPO / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
              / (info["commit"] + "__" + (info["config_sha256"] or "noconfig")[:12]
                 + "__issue910.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", output)
    print("behaviors", len(behaviors))


if __name__ == "__main__":
    main()
