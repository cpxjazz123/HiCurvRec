"""Issue #935: QuaSID v2 Stage2 layer record + final checkpoint reload."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_hgrec3_rq"
RUN_ID = "stage2_54833fa6bb724913bf7b63e7a26d3e6c"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
SRC = RUN.parent / "src"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SRC))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sid_rows(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)


def _occupancy(tokens: np.ndarray) -> list[int]:
    return [int(len(np.unique(tokens[:, level]))) for level in range(tokens.shape[1])]


def reload_check() -> dict:
    import train_rqvae as trainer
    from model.model import RQVAE

    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    features = torch.from_numpy(embeddings)
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1],
                  distance=trainer.DISTANCE).to(device)
    checkpoint = torch.load(RUN / "rqvae_best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        raw = model.get_indices(features.to(device), infer_use_sk=False)
    raw = raw.cpu().numpy().astype(np.int64)
    exported = _sid_rows(RUN / "item_sids.json")[:, :3]
    trainer_json = _sid_rows(RUN / "item_sids.trainer.json")[:, :3]
    npy = np.load(RUN / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
    return {
        "differing_items": int((raw != exported).any(axis=1).sum()),
        "items": int(len(exported)),
        "restored_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "npy_vs_canonical_differing": int((npy != exported).any(axis=1).sum()),
        "trainer_json_vs_canonical_differing": int((trainer_json != exported).any(axis=1).sum()),
        "raw_occupancy": _occupancy(raw),
        "export_occupancy": _occupancy(exported),
        "raw_unique": int(len(np.unique(raw, axis=0))),
        "raw_collision": float(1.0 - len(np.unique(raw, axis=0)) / len(raw)),
    }


def main() -> None:
    payload = json.loads(SID.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(SID)
    receipt = json.loads((RUN / "completion_receipt.json").read_text())
    reload = reload_check()
    if reload["differing_items"] != 0:
        raise RuntimeError("final checkpoint reload changed the exported SID")
    metrics = [json.loads(line) for line in
               (RUN / "logs" / "training_metrics.jsonl").read_text(
                   encoding="utf-8").splitlines() if line.strip()]
    train_by_epoch = {row["epoch"]: row for row in metrics
                      if row.get("event") == "train" and "epoch" in row}
    trend = []
    for row in metrics:
        if row.get("event") != "eval" or "collision" not in row:
            continue
        if row["epoch"] < 200:
            continue
        source = train_by_epoch.get(row["epoch"], {})
        trend.append({
            "epoch": row["epoch"],
            "collision": row["collision"],
            "raw_unique": row.get("raw_unique"),
            "recon": source.get("recon"),
            "quantization": source.get("quantization"),
            "lr": row.get("lr", source.get("lr")),
        })
    items = len(rows)
    occupancy = cat["codebook_occupancy"]
    report = {
        "schema": "genrec.sid_layers/1",
        "issue": 942,
        "label": "hgrec_v2_full_run1",
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(SID.resolve()), "sha256": digest},
        "sid_path": str(SID.resolve()),
        "sid_sha256": digest,
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "items": items,
        "pairs": int(pq.read_metadata(train).num_rows),
        "stage2_protocol": {
            "world_size": next(r for r in metrics if r.get("event") == "train_start").get("world_size"),
            "batch_size_per_rank": next(r for r in metrics if r.get("event") == "train_start").get("batch_size_per_rank"),
            "global_batch_size": next(r for r in metrics if r.get("event") == "train_start").get("total_batch_size"),
            "last_epoch": receipt.get("last_epoch"),
            "exit_code": receipt.get("exit_code"),
            "source_digest": receipt.get("source_digest"),
            "steps_per_epoch": 3,
            "total_steps": 3000,
            "warmup_steps": 150,
            "per_batch_optimizer_step": True,
        },
        "l1_hard_er": val["l1_hard_er"],
        "l1_positive_hit_rate": val["l1_positive_hit_rate"],
        "l1_negative_hit_probability": val["l1_negative_hit_probability"],
        "positive_hit_rates_by_level": val["positive_hit_rates_by_level"],
        "negative_hit_probabilities_by_level": val["negative_hit_probabilities_by_level"],
        "positive_hits_by_level": val["positive_hits_by_level"],
        "expected_negative_mass_by_level": val["expected_negative_mass_by_level"],
        "conditional_g3": val["conditional_g3"],
        "conditional_log_enrichment_bits": val["conditional_log_enrichment_bits"],
        "conditional_prefix_survival_difference": val["conditional_prefix_survival_difference"],
        "validation_rows": {"rows": val["rows"], "effective_rows": val["effective_rows"],
                            "excluded_empty_history": val["excluded_empty_history"],
                            "excluded_empty_negative_population": val[
                                "excluded_empty_negative_population"]},
        "l1_collision": 1.0 - occupancy[0] / items,
        "l2_collision": 1.0 - cat["distinct_l2_prefixes"] / items,
        "l3_collision": cat["l3_collision"],
        "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
        "l1_distinct": occupancy[0],
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_trigrams": cat["distinct_l3_triples"],
        "distinct_full": int(len(np.unique(rows, axis=0))),
        "codebook_occupancy": occupancy,
        "raw_occupancy": reload["raw_occupancy"],
        "raw_collision": reload["raw_collision"],
        "raw_unique": reload["raw_unique"],
        "dynamics_trend_epoch_ge_200": trend,
        "entropy_bits": {"L1": cat["prefix_entropy_bits"][0],
                         "L2": cat["prefix_entropy_bits"][1],
                         "L3": cat["prefix_entropy_bits"][2]},
        "checkpoint": {"path": str(RUN / "rqvae_best.pth"),
                       "sha256": sha256(RUN / "rqvae_best.pth")},
        "checkpoint_reload": reload,
        "read_stage3_scores": False,
        "notes": ("issue942 QuaSID v2 Stage2 before Stage3; checkpoint reload 0 "
                  "differences; trend every 50 epochs"),
    }
    out = REPO / "results/research/issue942" / "STAGE2_METRICS.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    canonical = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "run_id", "sid_sha256", "l1_hard_er", "l1_collision", "l2_collision",
        "l3_collision", "l3_refinement_gain_bits", "codebook_occupancy",
        "raw_occupancy", "raw_collision", "l1_positive_hit_rate",
        "l1_negative_hit_probability", "conditional_log_enrichment_bits")}, indent=1))
    print(json.dumps({"reload": {k: reload[k] for k in
                                 ("differing_items", "items", "restored_sha256")}}, indent=1))
    print(canonical)


if __name__ == "__main__":
    main()
