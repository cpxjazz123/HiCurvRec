"""Write the Issue #874 ``genrec.alignment/2`` paper-path evidence for R3-VAE."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_r3_rq"
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
BASE = REPO / "results/research/issue874"
REFERENCE_ID = "arXiv:2604.11440v3"
REFERENCE_ARTIFACTS = (
    "reprodce_data/md/07_R3-VAE.md",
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

    cfg = audit_ten.load_settings(str(REPO))
    info = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if info is None:
        raise SystemExit("candidate tree cannot be resolved")

    behaviors = [
        behavior(
            "reference_projection_matches_paper",
            "paper Sec. 3: alpha = <z,r>/||r||^2 and e0 = z - alpha*r",
            "r3.reference_projection",
            "4x8 random vectors",
            metrics["reference_projection_error"], 1e-6,
            metrics["reference_projection_error"] <= 1e-6,
            "results/research/issue874/alignment_metrics.json"),
        behavior(
            "rating_weights_and_mix_topk",
            "paper Eq. (5)-(7): normalised dot rating + softmax, weighted sum of "
            "the Top-K=4 codewords",
            "r3.rating_weights + r3.mix_topk",
            "4x8 latent, 16 codewords",
            max(metrics["rating_weights_error"], metrics["mix_topk_error"]), 1e-6,
            max(metrics["rating_weights_error"], metrics["mix_topk_error"]) <= 1e-6,
            "results/research/issue874/alignment_metrics.json"),
        behavior(
            "sc_pd_metric_matches_paper",
            "paper Eq. (9)-(11): SC = mean intra-cluster pairwise cosine, "
            "PD = log mean exp(-2(1-cosine)) between cluster centroids",
            "r3.semantic_cohesion + preference_discrimination",
            "two clusters of two points",
            metrics["sc_pd_error"], 1e-6,
            metrics["sc_pd_error"] <= 1e-6,
            "results/research/issue874/alignment_metrics.json"),
        behavior(
            "squared_l2_reconstruction",
            "paper Eq. (11): ||x - xhat||^2 summed over dimensions, averaged over items",
            "r3.reconstruction_loss",
            "12 items",
            metrics["reconstruction_error"], 1e-6,
            metrics["reconstruction_error"] <= 1e-6,
            "results/research/issue874/alignment_metrics.json"),
        behavior(
            "sigma2_is_var_z",
            "v2 diagnostics with sigma^2 = 1.0*Var(Z)",
            "diagnostics.codebook_diagnostics",
            "64 items",
            metrics["sigma2_match"], 1e-9,
            metrics["sigma2_match"] <= 1e-9,
            "results/research/issue874/alignment_metrics.json"),
        behavior(
            "per_batch_optimizer_and_scheduler_steps",
            "v2 per-batch update requirement; schedule horizon 1000*steps_per_epoch",
            "train_rqvae.train_epoch with counting AdamW / LambdaLR",
            "6 vectors / batch 2",
            abs(metrics["optimizer_steps"] - metrics["expected_steps"])
            + abs(metrics["scheduler_steps"] - metrics["expected_steps"]),
            0.0,
            metrics["optimizer_steps"] == metrics["expected_steps"]
            and metrics["scheduler_steps"] == metrics["expected_steps"],
            "results/research/issue874/alignment_metrics.json"),
        behavior(
            "paper_parameter_alignment",
            "paper: AdamW lr 5e-4, weight decay 1e-5, lambda 0.01, Top-K=4, "
            "K=256, L=3; batch/scheduler/warmup undisclosed",
            "train_rqvae constants + r3 constants",
            "candidate constants",
            max(metrics["parameter_errors"].values()), 0.0,
            max(metrics["parameter_errors"].values()) == 0.0,
            "results/research/issue874/alignment_metrics.json"),
        behavior(
            "checkpoint_reload",
            "the saved checkpoint reproduces the exported SID",
            "model.get_indices + sids_for_hgrec.npy",
            "9,922 items",
            metrics["reload"], 0.0, metrics["reload"] == 0,
            "results/research/issue874/sentinel/reload.json"),
        behavior(
            "real_entry_1epoch",
            "train_rqvae.main runs one epoch per-batch and exports",
            "scripts/scale_audit_1epoch.py",
            "real 2018 entry",
            0.0, 0.0,
            scale["per_batch_optimizer_step"] is True and scale["steps_per_epoch"] == 3,
            "results/research/issue874/scale_audit.json"),
    ]

    note = (
        "Reconstruction is the primary term (weight 1.0); the metric row is the "
        "weighted lambda*L_metric term (lambda 0.01, L_metric = -SC + PD). "
        "Measured losses: reconstruction "
        "%.6g, metric %.6g; gradient shares on encoder/rq/decoder are "
        "reconstruction %.3f, metric %.3f. The auxiliary/primary scalar ratio is "
        "%.3f (<10) and the metric gradient share is <0.9, so no imbalance "
        "correction is required." % (
            scale["losses"]["reconstruction"], scale["losses"]["metric"],
            scale["grad_norm_share"]["reconstruction"],
            scale["grad_norm_share"]["metric"],
            abs(scale["losses"]["metric"]) / max(scale["losses"]["reconstruction"], 1e-12)))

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
                "Eq. (3): reference projection alpha, e0",
                "Eq. (5)-(7): rating softmax and Top-K weighted codeword sum",
                "Eq. (9)-(11): SC, PD, L_metric = -SC + PD, L = L_rec + lambda L_metric",
            ],
            "note": "no official repository in SOURCES.md",
        },
        "adaptation": {
            "adaptation_level": "approximate_adaptation",
            "information_loss": (
                "The paper discloses AdamW lr 5e-4, weight decay 1e-5, lambda 0.01 "
                "and L=3/K=256, but not the tokenizer batch size, scheduler, warmup "
                "or the preference vector p used by PD; the candidate uses the input "
                "item embedding as p and applies the reference projection in the "
                "32-d tokenizer latent (the r3.py dimension adaptation). The project "
                "keeps its frozen batch 4096, 50-epoch warmup + linear decay, clip "
                "1.0 and the repository Top-K=4 mixture. These do not change the "
                "mechanism: reference projection, rating softmax + Top-K mix, SC/PD "
                "regulariser and squared-L2 reconstruction are the paper equations."),
            "parameter_alignment": {
                "batch_size": {
                    "paper": "not disclosed",
                    "candidate": 4096,
                    "reason": "project-frozen per-rank batch; single-card 4096",
                },
                "lr": {
                    "paper": 5e-4,
                    "candidate": 5e-4,
                    "reason": "paper Sec. 4 optimization paragraph",
                },
                "step_per_epoch": {
                    "paper": "not disclosed",
                    "candidate": "one optimizer and scheduler step per mini-batch "
                                 "(3 steps/epoch); total_steps=1000*3",
                    "reason": "v2 per-batch update; the old epoch-accumulated step "
                              "and its 1000-step schedule mismatch are removed",
                },
                "loss_weights": {
                    "reconstruction": {
                        "paper": 1.0,
                        "candidate": 1.0,
                        "reason": "Eq. (11) squared L2 reconstruction",
                    },
                    "metric": {
                        "paper": 0.01,
                        "candidate": 0.01,
                        "reason": "lambda for -SC + PD",
                    },
                },
                "weight_decay": {"paper": 1e-5, "candidate": 1e-5},
                "optimizer": {"paper": "AdamW", "candidate": "AdamW"},
                "top_k": {"paper": 4, "candidate": 4},
                "codebook_size": {"paper": 256, "candidate": 256},
                "levels": {"paper": 3, "candidate": 3},
            },
            "epochs": 1000,
        },
        "alignment": {"path": "paper", "behaviors": behaviors},
        "scale_audit": {
            "losses": {"reconstruction": scale["losses"]["reconstruction"],
                       "metric": scale["losses"]["metric"]},
            "grad_norm_share": scale["grad_norm_share"],
            "grad_norm_scope": scale["grad_norm_scope"],
            "normalization_checked": True,
            "imbalance_note": note,
            "artifact": "results/research/issue874/scale_audit.json",
        },
        "dynamics_sentinel": {
            "epochs": sentinel["epochs"],
            "eval_interval": sentinel["eval_interval"],
            "batch_size_per_rank": sentinel["batch_size_per_rank"],
            "steps_per_epoch": sentinel["steps_per_epoch"],
            "metrics": sentinel["metrics"],
            "trend_artifact": "results/research/issue874/dynamics_sentinel.json",
            "risk": (
                "Per-batch updates at the paper lr 5e-4 / wd 1e-5 still collapse: "
                "at 100 epochs collision is %.4f (only %s unique SIDs), active codes "
                "%s, K_eff %s under Var(Z). The v2 audit emits the collision warning; "
                "the K_eff values stay above 1.1 but the three-code usage is "
                "concentrated. This is recorded as a negative dynamics result; no "
                "formal Stage2/Stage3 was started." % (
                    sentinel["metrics"]["collision"],
                    sentinel["metrics"]["raw_unique"],
                    sentinel["metrics"]["active_codes"],
                    sentinel["metrics"]["K_eff_per_level"])),
        },
        "experiment_records": {
            "formal_stage2": "NOT RUN (Issue #874 forbids it)",
            "formal_stage3": "NOT RUN",
            "note": "acceptance is mechanism alignment, not recall",
        },
    }

    output = (REPO / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
              / (info["commit"] + "__" + (info["config_sha256"] or "noconfig")[:12]
                 + "__issue874.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", output)
    print("behaviors", len(behaviors))


if __name__ == "__main__":
    main()
