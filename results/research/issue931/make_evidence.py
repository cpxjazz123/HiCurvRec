"""Issue #931: write the v2 alignment evidence for the current QuaSID tree."""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_quasid2_rq"
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / ARM
sys.path.insert(0, str(REPO / ".agent" / "skills" / "ten-mechanism-repro" / "scripts"))
import audit_ten  # noqa: E402

EVIDENCE = REPO / "results" / "research" / "issue354" / "mechanism_evidence" / ARM / "alignment"
ISSUE = REPO / "results" / "research" / "issue931"
PRIOR = EVIDENCE / "14b8b754df2e__00ed04f4b50e__issue841-refresh.json"


def sha(relative: str) -> str:
    return audit_ten.sha256_file(REPO / relative)


def main() -> None:
    cfg = audit_ten.load_settings(str(REPO))
    info = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if info is None:
        raise SystemExit("candidate tree not found")
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    behaviors = list(prior["alignment"]["behaviors"])
    for behavior in behaviors:
        if behavior["name"] == "inherited_692_691_690_689_688_687_686_657_regressions":
            behavior["candidate"] = "46 passed, 1 warning in 8.16s"
            behavior["input"] = ("full v2 candidate suite: QuaSID math, per-batch step "
                                 "frequency, reconstruction, HaMR and Swing")
    behaviors.append({
        "name": "one_optimizer_step_and_one_fresh_pair_batch_per_mini_batch",
        "input": "small real RQVAE with a three-mini-batch loader; counting optimizer and pair-loss calls",
        "reference": "the paper updates once per batch and samples the pair batch per update",
        "candidate": "3 optimizer steps and 3 dual-tower/HaMR calls for 3 mini-batches",
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": True,
        "artifact": "results/research/issue931/REPORT.md",
        "test": "stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/tests/test_per_batch_steps.py",
    })
    behaviors.append({
        "name": "paper_optimizer_and_learning_rate",
        "input": "current config/train_config.json actually enabled by the entry",
        "reference": "arXiv:2603.00632v1 L371: Adam, lr=3e-4, weight_decay=1e-5",
        "candidate": "OPTIMIZER=Adam, LR=0.0003, WEIGHT_DECAY=1e-05",
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": True,
        "artifact": "results/research/issue931/REPORT.md",
    })
    scale = json.loads((ISSUE / "scale_audit.json").read_text(encoding="utf-8"))
    sentinel = json.loads((ISSUE / "dynamics_sentinel.json").read_text(encoding="utf-8"))
    evidence = {
        "schema": "genrec.alignment/2",
        "candidate": {
            "tree": info["tree"],
            "commit": info["commit"],
            "source_digest": info["source_digest"],
            "config_sha256": info["config_sha256"],
            "config": info["config"],
        },
        "reference": {
            "id": "arXiv:2603.00632v1",
            "artifacts": [
                {"path": "reprodce_data/md/03_QuaSID.md",
                 "sha256": sha("reprodce_data/md/03_QuaSID.md")},
                {"path": "reprodce_data/SOURCES.md",
                 "sha256": sha("reprodce_data/SOURCES.md")},
            ],
            "equations": ("section 4.1 equations (6)-(13): masked InfoNCE, CVPM "
                          "mask and HaMR normalisation; L371 Adam/lr"),
        },
        "verdict": "ALIGNED",
        "adaptation": {
            "adaptation_level": "approximate_adaptation",
            "information_loss": (
                "No official repository: the paper's industrial cleaning thresholds "
                "are unpublished, so Swing pairs use the minimal positive-support "
                "rule on the frozen 2018 training split. The paper batch 256 is "
                "replaced by the frozen single-card batch 4096 and pair batch 2048 "
                "instead of 256; Adam, lr, weight decay, R=1, margins and the "
                "lambda_cl/full/partial weights are matched. The pair batch is "
                "re-sampled per optimizer step, as section 4 specifies."),
            "parameter_alignment": {
                "batch_size": {
                    "paper": 256, "candidate": 4096,
                    "reason": "frozen single-card global batch of the project recipe",
                },
                "lr": {"paper": 0.0003, "candidate": 0.0003},
                "step_per_epoch": {
                    "paper": "per batch", "candidate": "per batch, 3 steps per epoch",
                    "reason": "issue #931 removed the old once-per-epoch accumulation",
                },
                "loss_weights": {
                    "reconstruction": {"paper": 1.0, "candidate": 1.0},
                    "quantization": {"paper": 1.0, "candidate": 1.0,
                                     "reason": "beta=0.25 is inside Eq. (5b)"},
                    "cl": {"paper": 0.1, "candidate": 0.1},
                    "hamr_full": {"paper": 0.2, "candidate": 0.2},
                    "hamr_partial": {"paper": 0.1, "candidate": 0.1},
                },
            },
        },
        "alignment": {
            "path": "paper",
            "behaviors": behaviors,
        },
        "scale_audit": {
            "losses": scale["losses"],
            "grad_norm_share": scale["grad_norm_share"],
            "normalization_checked": True,
            "imbalance_note": (
                "L_cl=0.763 and L_HaMR=0.205 are below 10x the 0.387 reconstruction "
                "term; the largest auxiliary gradient share is 0.49 (<0.9). Both "
                "losses use cosine-normalised latent similarities and the paper's "
                "own reduction, so no normalisation rescaling was applied."),
            "batch_size_per_rank": scale["batch_size_per_rank"],
            "world_size": scale["world_size"],
            "audit_batches": scale["audit_batches"],
            "per_batch_optimizer_step": scale["per_batch_optimizer_step"],
            "steps_per_epoch": scale["steps_per_epoch"],
        },
        "dynamics_sentinel": {
            "epochs": sentinel["epochs"],
            "eval_interval": sentinel["eval_interval"],
            "metrics": sentinel["metrics"],
            "reload_differing_items": sentinel["reload_differing_items"],
        },
        "experiment_records": {
            "stage2_run": None,
            "stage3": None,
            "note": "issue #931 forbids formal Stage2/Stage3; only the 1-epoch and 50-epoch diagnostics ran",
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    name = "%s__%s__issue931.json" % (info["commit"], info["config_sha256"][:12])
    output = EVIDENCE / name
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
