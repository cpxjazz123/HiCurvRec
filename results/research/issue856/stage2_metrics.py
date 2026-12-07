"""Issue #856 Stage2 layered record for the HG-Rec v2 formal run.

Written after Stage2 and before any Stage3 score is read (CLAUDE.md §63).
Uses the frozen issue252 layer/validation definitions and the Poincare
diagnostics; the legacy conditional G3 is recorded as MISSING, never invented.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path("/fs04/ar57/wenyu/GeneRec")
ARM = "TIGER_2018_hgrec3_rq"
RUN = "stage2_51a1206368a04070a095530ab73fb560"
SOURCE_COMMIT = "f92f176746f4122b2ef5a19c4635814fe0c8e09a"
SOURCE_DIGEST = "22881323ab09d1cb4799ef8a0239a87e53eacd60932cf4be49c2653a963d9a12"
CONFIG_SHA256 = "ccf6e4c5f203b8bf8cda0914d37bb7208e4d9d337f081282fd2b14bcd332ac88"

sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    run_dir = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM
    run = run_dir / "result"
    src = run_dir / "src"
    sid = (run / "item_sids.json").resolve()
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)

    records = [json.loads(line) for line in
               (run / "logs/training_metrics.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    train_start = next(row for row in records if row.get("event") == "train_start")
    details = next(row for row in records if row.get("event") == "train_start_details")
    train_end = next(row for row in records if row.get("event") == "train_end")
    final_train = [row for row in records if row.get("event") == "train"][-1]
    final_eval = [row for row in records if row.get("event") == "eval"][-1]

    sys.path.insert(0, str(src))
    import train_rqvae as trainer  # noqa: E402
    import diagnostics as tree_diag  # noqa: E402
    from model import RQVAE  # noqa: E402

    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1],
                  distance=trainer.DISTANCE).to(device)
    checkpoint_path = run / "rqvae_best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        with torch.no_grad():
            restored = model.get_indices(
                torch.from_numpy(embeddings).to(device)).cpu().numpy().astype(np.int64)
            live = tree_diag.codebook_diagnostics(model, torch.from_numpy(embeddings))
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    exported = np.load(run / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
    differing = int((restored != exported).any(axis=1).sum())
    if differing:
        raise RuntimeError("checkpoint reload changed %d semantic SIDs" % differing)
    levels = live["levels"]
    live_metrics = {
        "active_codes": [row["used_codes"] for row in levels],
        "perplexity": [row["perplexity"] for row in levels],
        "O_pi_per_level": [row["O_pi"] for row in levels],
        "K_eff_per_level": [row["K_eff"] for row in levels],
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "sigma2": live["sigma2"],
        "metric": live["metric"],
        "level_metrics": levels,
    }

    report = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN,
        "candidate": {"commit": SOURCE_COMMIT, "source_digest": SOURCE_DIGEST,
                      "config_sha256": CONFIG_SHA256},
        "sid": {"path": str(sid), "sha256": digest},
        "sid_path": str(sid),
        "sid_sha256": digest,
        "checkpoint": {"path": str(checkpoint_path.resolve()),
                       "sha256": sha256(checkpoint_path)},
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "valid_input": str(valid),
        "valid_input_sha256": sha256(valid),
        "items": len(rows),
        "pairs": int(pq.read_metadata(train).num_rows),
        "l1_hard_er": val["l1_hard_er"],
        "l1_pos_prefix_hit": val["l1_positive_hit_rate"],
        "l1_neg_prefix_hit": val["l1_negative_hit_probability"],
        "l1_distinct": cat["codebook_occupancy"][0],
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_trigrams": cat["distinct_l3_triples"],
        "distinct_full": int(len(np.unique(rows, axis=0))),
        "l3_collision": cat["l3_collision"],
        "l4_collision": 0.0,
        "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
        "conditional_g3_bits": None,
        "conditional_g3": val.get("conditional_g3"),
        "conditional_log_enrichment_bits": val.get("conditional_log_enrichment_bits"),
        "entropy_bits": {
            "L1": cat["prefix_entropy_bits"][0],
            "L2": cat["prefix_entropy_bits"][1],
            "L3": cat["prefix_entropy_bits"][2],
        },
        "codebook_occupancy": cat["codebook_occupancy"],
        "trainer_final_collision": train_end.get("final_collision"),
        "trainer_unique_after_extend": train_end.get("unique_after_extend"),
        "trainer_final_epoch": final_train.get("epoch"),
        "trainer_final_dynamics": {
            "collision": final_eval.get("collision"),
            "level_unique": final_eval.get("level_unique"),
        },
        "checkpoint_dynamics": live_metrics,
        "reload": {"differing_items": differing,
                   "raw_collision": float(1.0 - len(np.unique(restored, axis=0)) / len(restored)),
                   "checkpoint_collision": checkpoint.get("collision")},
        "train_start": {
            key: train_start.get(key)
            for key in ("epochs", "batch_size_per_rank", "total_batch_size", "lr",
                        "weight_decay", "beta", "optimizer", "warmup_epochs",
                        "gradient_clip_norm", "codebook_size", "world_size")
        },
        "train_start_details": details,
        "export_manifest": json.loads((run / "export_manifest.json").read_text()),
        "wall_time_s": train_end.get("total_wall_time_s"),
        "gpu_probe": {"mode": "single-gpu", "visible_count": 1, "required": 4},
        "recorded_before_stage3": True,
    }

    target = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "record": str(target), "sid_sha256": digest,
        "collision": cat["l3_collision"], "l1_hard_er": val["l1_hard_er"],
        "checkpoint_dynamics": {key: live_metrics[key] for key in
                                ("active_codes", "K_eff_per_level", "O_pi_per_level")},
        "reload_differing_items": differing,
    }, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
