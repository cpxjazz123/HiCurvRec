"""Issue #866 Stage2 layered record for the DRQ v2 formal run.

Written after Stage2 and before any Stage3 score is read (CLAUDE.md §63).
The Stage-2 refit runs inside the entry at the endpoint; this record reads the
post-refit codebooks with sigma^2 = 1.0*Var(Z).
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
ARM = "TIGER_2018_drqk_rq"
RUN = "stage2_6e76ef9265a94c0c92a41f36f2c98000"
SOURCE_COMMIT = "9d372b450b7fc854327b63b0c46a88afcb332df2"
SOURCE_DIGEST = "04980ed0bc7952c63b7735aa90004b9713bdca35a42ca5753a9d6dfbcad825df"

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

    sys.path.insert(0, str(src))
    import train_rqvae as trainer  # noqa: E402
    import diagnostics as tree_diag  # noqa: E402
    from model import RQVAE  # noqa: E402

    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    checkpoint_path = run / "rqvae_best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        with torch.no_grad():
            live = tree_diag.codebook_diagnostics(model, torch.from_numpy(embeddings))
            restored = model.get_indices(
                torch.from_numpy(embeddings).to(device)).cpu().numpy().astype(np.int64)
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    exported_json = rows[:, :3]
    exported_npy = np.load(run / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
    differing = int((restored != exported_json).any(axis=1).sum())
    differing_npy = int((restored != exported_npy).any(axis=1).sum())
    if differing:
        raise RuntimeError("checkpoint reload changed %d semantic SIDs" % differing)

    report = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN,
        "candidate": {"commit": SOURCE_COMMIT, "source_digest": SOURCE_DIGEST,
                      "config_sha256": None},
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
        "trainer_pre_refit_collision": train_end.get("final_collision"),
        "trainer_unique_after_extend": train_end.get("unique_after_extend"),
        "trainer_final_epoch": final_train.get("epoch"),
        "checkpoint_dynamics": live,
        "reload": {"differing_items": differing,
                   "differing_items_vs_trainer_npy": differing_npy,
                   "raw_collision": live["collision"],
                   "checkpoint_collision": checkpoint.get("collision"),
                   "drq": checkpoint.get("drq")},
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
        "pre_refit_collision": train_end.get("final_collision"),
        "post_refit_dynamics": {key: live[key] for key in
                                ("collision", "active_codes", "K_eff_per_level",
                                 "O_pi_per_level", "sigma2")},
        "reload_differing_items": differing,
        "wall_time_s": train_end.get("total_wall_time_s"),
    }, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
