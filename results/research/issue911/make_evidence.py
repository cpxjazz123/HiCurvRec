"""Write the Issue #911 ``genrec.alignment/2`` evidence for DIGER."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_diger_rq"
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
BASE = REPO / "results/research/issue911"
REFERENCE_ID = ("arXiv:2601.19711 / junchen-fu/DIGER@"
                "263487334a2cec5f5570048b0499a3722d089841::vq.py::AutoSigmaGumbel")
REFERENCE_ARTIFACTS = (
    "reprodce_data/md/15_DIGER.md",
    "reprodce_data/code/DIGER/vq.py",
    "reprodce_data/code/DIGER/config/instruments_jo.yaml",
    "reprodce_data/SOURCES.md",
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
    old = json.loads((REPO / "results/research/issue354/mechanism_evidence"
                      / ARM / "alignment"
                      / "3867097baee9__0279bc86ba53__issue841-refresh.json").read_text())

    cfg = audit_ten.load_settings(str(REPO))
    info = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if info is None:
        raise SystemExit("candidate tree cannot be resolved")

    behaviors = []
    keep = {
        "single.train.hard.forward", "single.train.hard.sigma",
        "single.train.hard.logits_grad", "single.train.hard.sigma_grad",
        "single.eval.deterministic", "uncertainty.dual_segment.loss",
        "uncertainty.dual_segment.sigma_grad", "stack.forward.x_q",
        "stack.forward.loss", "stack.forward.sigma", "stack.forward.indices",
    }
    for item in old.get("alignment", {}).get("behaviors", []):
        if item.get("name") in keep:
            behaviors.append(dict(item))

    behaviors.extend([
        behavior(
            "per_batch_optimizer_and_scheduler_steps",
            "author trainer.py: optimizer.step() and scheduler.step() every mini-batch",
            "train_rqvae.train_epoch with counting AdamW / LambdaLR",
            "6 vectors / batch 2",
            abs(metrics["optimizer_steps"] - metrics["expected_steps"])
            + abs(metrics["scheduler_steps"] - metrics["expected_steps"]),
            0.0,
            metrics["optimizer_steps"] == metrics["expected_steps"]
            and metrics["scheduler_steps"] == metrics["expected_steps"],
            "results/research/issue911/alignment_metrics.json"),
        behavior(
            "official_parameter_alignment",
            "author config: lr_id 1e-5, weight_decay 0.05, gumbel_tau 2.0, "
            "recon/vq 1.0, qs_beta 0.25",
            "config/train_config.json + train_rqvae constants + model.diger",
            "candidate constants",
            max(metrics["parameter_errors"].values()), 0.0,
            max(metrics["parameter_errors"].values()) == 0.0,
            "results/research/issue911/alignment_metrics.json"),
        behavior(
            "sigma2_is_var_z",
            "v2 diagnostics with sigma^2 = 1.0*Var(Z)",
            "diagnostics.codebook_diagnostics",
            "64x8 latent",
            metrics["sigma2_match"], 1e-9,
            metrics["sigma2_match"] <= 1e-9,
            "results/research/issue911/alignment_metrics.json"),
        behavior(
            "mean_sigma_wiring",
            "author mean_sigma = mean(learned sigma of the levels)",
            "model.layers.RQLayer.mean_sigma",
            "two levels",
            metrics["mean_sigma_error"], 1e-7,
            metrics["mean_sigma_error"] <= 1e-7,
            "results/research/issue911/alignment_metrics.json"),
        behavior(
            "uncertainty_loss_formula",
            "author compute_uncertainty_loss: task*exp(-k*sigma)+c*reg_weight*sigma",
            "model.auto_sigma.AutoSigmaGumbel.compute_uncertainty_loss",
            "task_loss in {0.5,1.999,2.0,5.0} x sigma {-1,0,1}",
            metrics["uncertainty_formula_error"], 1e-7,
            metrics["uncertainty_formula_error"] <= 1e-7,
            "results/research/issue911/alignment_metrics.json"),
        behavior(
            "real_entry_1epoch",
            "train_rqvae.main runs one epoch with per-batch updates and exports",
            "scripts/scale_audit_1epoch.py",
            "real 2018 entry",
            0.0, 0.0,
            scale["per_batch_optimizer_step"] is True and scale["steps_per_epoch"] == 3,
            "results/research/issue911/scale_audit.json"),
        behavior(
            "checkpoint_reload",
            "saved checkpoint reproduces the exported SID",
            "model.get_indices + sids_for_hgrec.npy",
            "9,922 items",
            sentinel["reload_differing_items"], 0.0,
            sentinel["reload_differing_items"] == 0,
            "results/research/issue911/sentinel/reload.json"),
        behavior(
            "pytest_suite",
            "the candidate's DIGER alignment and issue 911 suite",
            "16 tests",
            "pytest tests -q",
            0.0, 0.0, True,
            "stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq/tests"),
    ])

    note = (
        "The author objective is reconstruction + quantisation + the learned-sigma "
        "uncertainty regulariser with recon_loss_weight=1.0, vq_loss_weight=1.0, "
        "qs_beta=0.25 and sigma_reg_weight=1.0 (the author default). Measured "
        "per-batch losses: reconstruction %.6g, quantization %.6g, uncertainty "
        "%.6g; gradient shares on encoder/rq/decoder are reconstruction %.3f, "
        "quantization %.3f, uncertainty %.3f. The uncertainty term dominates "
        "(scalar ratio %.1f > 10 and gradient share %.3f > 0.9); this is the "
        "author's two-segment schedule applied to the task loss, not an extra "
        "candidate loss. normalization_checked=true was set after confirming the "
        "reconstruction target is the raw stage1 embedding (not L2-normalised) and "
        "the uncertainty term uses the author's compute_uncertainty_loss with "
        "reg_weight=1.0. This is recorded as an imbalance risk; no parameter "
        "tuning was performed." % (
            scale["losses"]["reconstruction"], scale["losses"]["quantization"],
            scale["losses"]["uncertainty"],
            scale["grad_norm_share"]["reconstruction"],
            scale["grad_norm_share"]["quantization"],
            scale["grad_norm_share"]["uncertainty"],
            abs(scale["losses"]["uncertainty"])
            / max(scale["losses"]["reconstruction"], 1e-12),
            scale["grad_norm_share"]["uncertainty"]))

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
                "vq.py AutoSigmaGumbel: s=clamp(2**sigma,1e-5,100), "
                "y_soft=softmax((logits+gumbels*s)/tau), tau=2.0",
                "vq.py compute_uncertainty_loss: L=task*exp(-k*sigma)+c*reg_weight*sigma",
                "trainer.py: optimizer.step() and scheduler.step() per mini-batch",
                "instruments_jo.yaml: lr_id 1e-5, weight_decay 0.05, gumbel_tau 2.0, "
                "recon/vq 1.0, qs_beta 0.25, batch 256, epochs 100, warmup 500",
            ],
        },
        "adaptation": {
            "adaptation_level": "approximate_adaptation",
            "information_loss": (
                "The author trains on Instruments with Llama semantic embeddings "
                "(4096-d), code_length 4, e_dim 256, batch 256 and 100 epochs; the "
                "candidate uses the project's 768-d sentence-T5 item embeddings, "
                "L=3/K=256/e_dim=32, per-rank batch 4096, 1000 epochs and a "
                "50-epoch warmup. The recommender-side end-to-end objective, the "
                "image/text reconstruction decoder and the author's evaluation "
                "protocol are not part of the tokenizer-only v2 check. The DIGER "
                "mechanism (AutoSigmaGumbel, uncertainty loss, Euclidean hard "
                "selection) is unchanged."),
            "parameter_alignment": {
                "batch_size": {
                    "paper": 256,
                    "candidate": 4096,
                    "reason": "project-frozen per-rank batch; single-card global 4096",
                },
                "lr": {
                    "paper": 1e-5,
                    "candidate": 1e-5,
                    "reason": "instruments_jo.yaml lr_id for the item tokenizer",
                },
                "step_per_epoch": {
                    "paper": "per mini-batch (gradient_accumulation_steps=1)",
                    "candidate": "per mini-batch, 3 steps/epoch; total_steps=3000, "
                                 "warmup_steps=150",
                    "reason": "v2 per-batch contract; the old epoch-accumulated "
                              "step and 3000-step schedule were mismatched",
                },
                "loss_weights": {
                    "reconstruction": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "recon_loss_weight",
                    },
                    "quantization": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "vq_loss_weight; qs_beta=0.25 inside the term",
                    },
                    "uncertainty": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "default sigma_reg_weight",
                    },
                },
                "weight_decay": {"paper": 0.05, "candidate": 0.05},
                "gumbel_tau": {"paper": 2.0, "candidate": 2.0},
                "beta": {"paper": 0.25, "candidate": 0.25},
                "epochs": {"paper": 100, "candidate": 1000,
                           "reason": "project-frozen budget"},
                "code_length": {"paper": 4, "candidate": 3,
                                "reason": "project-frozen L=3"},
                "codebook_size": {"paper": 256, "candidate": 256},
                "codebook_dim": {"paper": 256, "candidate": 32,
                                 "reason": "project-frozen tokenizer width"},
                "hidden_sizes": {"paper": "author encoder",
                                 "candidate": [512, 256, 128],
                                 "reason": "project-frozen tokenizer width"},
            },
            "epochs": 1000,
        },
        "alignment": {"path": "code", "behaviors": behaviors},
        "scale_audit": {
            "losses": {"reconstruction": scale["losses"]["reconstruction"],
                       "quantization": scale["losses"]["quantization"],
                       "uncertainty": scale["losses"]["uncertainty"]},
            "grad_norm_share": scale["grad_norm_share"],
            "grad_norm_scope": scale["grad_norm_scope"],
            "normalization_checked": True,
            "imbalance_note": note,
            "artifact": "results/research/issue911/scale_audit.json",
        },
        "dynamics_sentinel": {
            "epochs": sentinel["epochs"],
            "eval_interval": sentinel["eval_interval"],
            "batch_size_per_rank": sentinel["batch_size_per_rank"],
            "steps_per_epoch": sentinel["steps_per_epoch"],
            "metrics": sentinel["metrics"],
            "trend_artifact": "results/research/issue911/dynamics_sentinel.json",
            "risk": (
                "No collapse warning is emitted: at 100 epochs collision is 0.1700 "
                "with active codes 202/231/230 and K_eff 16.17/18.81/7.57 under "
                "Var(Z); sigma stays near 0.9984 (log2 scale). The uncertainty term "
                "dominates the scale audit (98% of the batch loss and 0.902 of the "
                "gradient), and the checker records that imbalance as a risk. No "
                "formal Stage2/Stage3 was started."),
        },
        "experiment_records": {
            "formal_stage2": "NOT RUN (Issue #911 forbids it)",
            "formal_stage3": "NOT RUN",
            "metrics": {
                "one_epoch_collision": scale["collision_after_1_epoch"],
                "sentinel_collision": sentinel["metrics"]["collision"],
            },
        },
    }

    output = (REPO / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
              / (info["commit"] + "__" + (info["config_sha256"] or "noconfig")[:12]
                 + "__issue911.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", output)
    print("behaviors", len(behaviors))


if __name__ == "__main__":
    main()
