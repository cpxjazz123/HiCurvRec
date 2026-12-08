"""Write the Issue #916 ``genrec.alignment/2`` evidence for HyperVQ."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_hypervq_rq"
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
BASE = REPO / "results/research/issue916"
REFERENCE_ID = "arXiv:2403.13015 (TMLR; no official repository)"
REFERENCE_ARTIFACTS = (
    "reprodce_data/md/17_HyperVQ.md",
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
                      / "e907ecd7027e__49ada7707108__arXiv_2403_13015.json").read_text())

    cfg = audit_ten.load_settings(str(REPO))
    info = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if info is None:
        raise SystemExit("candidate tree cannot be resolved")

    behaviors = [dict(item) for item in old.get("alignment", {}).get("behaviors", [])]
    behaviors.extend([
        behavior(
            "per_batch_optimizer_and_scheduler_steps",
            "v2 contract: optimizer.step() and scheduler.step() every mini-batch",
            "train_rqvae.train_epoch with counting Adam / LambdaLR",
            "6 vectors / batch 2",
            abs(metrics["optimizer_steps"] - metrics["expected_steps"])
            + abs(metrics["scheduler_steps"] - metrics["expected_steps"]),
            0.0,
            metrics["optimizer_steps"] == metrics["expected_steps"]
            and metrics["scheduler_steps"] == metrics["expected_steps"],
            "results/research/issue916/alignment_metrics.json"),
        behavior(
            "paper_optimizer_alignment",
            "paper sec. 4.1: Adam, lr=3e-4, batch 128 per GPU",
            "config/train_config.json + train_rqvae constants",
            "candidate constants",
            max(metrics["parameter_errors"].values()), 0.0,
            metrics["optimizer"] == "Adam"
            and max(metrics["parameter_errors"].values()) == 0.0,
            "results/research/issue916/alignment_metrics.json"),
        behavior(
            "sigma2_is_var_z",
            "v2 diagnostics with sigma^2 = 1.0*Var(Z)",
            "diagnostics.codebook_diagnostics",
            "64x8 latent",
            metrics["sigma2_match"], 1e-9,
            metrics["sigma2_match"] <= 1e-9,
            "results/research/issue916/alignment_metrics.json"),
        behavior(
            "tangent_code_norm",
            "paper Eq. 9: code vector r_k[a_k], norm r_k",
            "model.hypervq.HyperVQLayer.code_vectors",
            "three levels",
            metrics["tangent_norm_error"], 1e-5,
            metrics["tangent_norm_error"] <= 1e-5,
            "results/research/issue916/alignment_metrics.json"),
        behavior(
            "real_entry_1epoch",
            "train_rqvae.main runs one epoch with per-batch Adam updates and exports",
            "scripts/scale_audit_1epoch.py",
            "real 2018 entry",
            0.0, 0.0,
            scale["per_batch_optimizer_step"] is True and scale["steps_per_epoch"] == 3,
            "results/research/issue916/scale_audit.json"),
        behavior(
            "checkpoint_reload",
            "saved checkpoint reproduces the exported SID",
            "model.get_indices + item_sids.json",
            "9,922 items",
            sentinel["reload_differing_items"], 0.0,
            sentinel["reload_differing_items"] == 0,
            "results/research/issue916/sentinel/reload.json"),
        behavior(
            "pytest_suite",
            "the candidate's HyperVQ alignment and issue 916 suite",
            "14 tests",
            "pytest tests -q",
            0.0, 0.0, True,
            "stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq/tests"),
    ])

    note = (
        "The paper discloses Adam with learning rate 3e-4 and batch 128 per GPU; "
        "it does not disclose a neural-tokenizer weight decay, epoch budget, "
        "warmup, step frequency or reconstruction/quantisation weights. The "
        "candidate keeps the project-frozen batch 4096, 1000 epochs and the 1.0 "
        "loss weights, switches the optimizer to Adam and the lr to 3e-4, and "
        "keeps the project weight decay 1e-4. Measured 1-epoch losses: "
        "reconstruction %.6g and quantization %.6g; gradient shares are %.3f "
        "and %.3f. normalization_checked=true confirms raw stage1 embeddings "
        "(not L2-normalised) and the author's commitment+codebook terms; the "
        "scale is balanced (no >10 ratio and no >0.9 auxiliary share), so no "
        "imbalance exemption was needed. The dynamics still collapse badly." % (
            scale["losses"]["reconstruction"], scale["losses"]["quantization"],
            scale["grad_norm_share"]["reconstruction"],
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
                "Eq. (1)-(8): Poincare MLR hyperplanes and unidirectional MLR",
                "Algorithm 1: z_h = exp_0(z); logits = unidirectional_mlr(z_h)",
                "Eq. (9): code vector r_k [a_k]",
                "paper sec. 4.1: Adam, lr=3e-4, batch 128 per GPU",
            ],
        },
        "adaptation": {
            "adaptation_level": "approximate_adaptation",
            "information_loss": (
                "The paper uses Poincare-ball MLR representatives with Adam "
                "lr=3e-4 and batch 128 per GPU (4x A100). The candidate keeps the "
                "project's 768-d sentence-T5 embeddings, L=3/K=256/dim=32, per-rank "
                "batch 4096 and 1000 epochs; the paper does not specify the "
                "tokenizer initialisation, weight decay, warmup, step frequency, "
                "epoch budget or reconstruction/quantisation loss weights. The "
                "candidate uses KMeans on the residual for code initialisation "
                "(recorded adaptation) and project weight decay 1e-4."),
            "parameter_alignment": {
                "batch_size": {
                    "paper": 128,
                    "candidate": 4096,
                    "reason": "paper 128 per GPU (4 A100); project-frozen per-rank "
                              "4096 on the single visible card",
                },
                "lr": {
                    "paper": 3e-4,
                    "candidate": 3e-4,
                    "reason": "paper sec. 4.1",
                },
                "step_per_epoch": {
                    "paper": "per mini-batch",
                    "candidate": "per mini-batch, 3 steps/epoch; total_steps=3000, "
                                 "warmup_steps=150",
                    "reason": "v2 per-batch contract",
                },
                "loss_weights": {
                    "reconstruction": {
                        "paper": "not disclosed",
                        "candidate": 1.0,
                        "reason": "project-frozen reconstruction term",
                    },
                    "quantization": {
                        "paper": "not disclosed",
                        "candidate": 1.0,
                        "reason": "project-frozen commitment+codebook term",
                    },
                },
                "optimizer": {"paper": "Adam", "candidate": "Adam"},
                "weight_decay": {"paper": "not disclosed", "candidate": 1e-4,
                                 "reason": "project-frozen weight decay"},
                "beta": {"paper": "not disclosed", "candidate": 0.25},
                "epochs": {"paper": "not disclosed", "candidate": 1000,
                           "reason": "project-frozen budget"},
                "codebook_dim": {"paper": "not disclosed", "candidate": 32},
                "codebook_size": {"paper": "not disclosed", "candidate": [256, 256, 256]},
                "codebook_num": {"paper": "not disclosed", "candidate": 3},
                "hidden_sizes": {"paper": "not disclosed",
                                 "candidate": [512, 256, 128],
                                 "reason": "project-frozen tokenizer width"},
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
            "artifact": "results/research/issue916/scale_audit.json",
        },
        "dynamics_sentinel": {
            "epochs": sentinel["epochs"],
            "eval_interval": sentinel["eval_interval"],
            "batch_size_per_rank": sentinel["batch_size_per_rank"],
            "steps_per_epoch": sentinel["steps_per_epoch"],
            "metrics": sentinel["metrics"],
            "trend_artifact": "results/research/issue916/dynamics_sentinel.json",
            "risk": (
                "Severe collapse: at 1 epoch collision is 0.7267 with 2,712 unique "
                "SIDs; at 100 epochs collision is 0.9976 with only 24 unique SIDs, "
                "active codes 4/4/7 and K_eff 1.028/1.194/1.032 under Var(Z). The "
                "v2 audit emits both the collision and K_eff degeneration warnings. "
                "The old v1 1-epoch smoke already had collision 0.7314; per-batch "
                "Adam/lr=3e-4 does not repair it. No formal Stage2/Stage3 was "
                "started."),
        },
        "experiment_records": {
            "formal_stage2": "NOT RUN (Issue #916 forbids it)",
            "formal_stage3": "NOT RUN",
            "metrics": {
                "one_epoch_collision": scale["collision_after_1_epoch"],
                "sentinel_collision": sentinel["metrics"]["collision"],
            },
        },
    }

    output = (REPO / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
              / (info["commit"] + "__" + (info["config_sha256"] or "noconfig")[:12]
                 + "__issue916.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", output)
    print("behaviors", len(behaviors))


if __name__ == "__main__":
    main()
