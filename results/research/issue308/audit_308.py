"""Issue #308: audit the complete 2018 Stage2/Stage3 sets and correlate SID metrics with R@10.

Model identity = the Stage2 immutable run (stage2_run_id) + the SID it exported (sha256).
Stage3 generations are grouped by that pair: repeated runs on the same SID stay traceable
but never count as independent models.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, ".")
from tools.issue252 import layer_metrics as lm
from tools.issue252.final_evaluation import load_sid

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
VALID = REPO / "results/stage0_build_parquet_2018/valid.parquet"
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
TEST = REPO / "results/stage0_build_parquet_2018/test.parquet"
N_ITEMS = 9922
STAGE3 = REPO / "results/stage3_T5Train"
RUNS = REPO / "results/stage2_RQ-VAE/_runs"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generations(arm: str) -> list[dict]:
    found = sorted((STAGE3 / arm).glob("logs/*/*/test_final.json"))
    out = []
    for path in found:
        block = json.loads(path.read_text())
        out.append({"generation": str(path.relative_to(STAGE3)), "block": block})
    return out


def main() -> int:
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    audit = {"schema": "genrec.issue308.audit/1",
             "valid_sha256": sha(VALID), "train_sha256": sha(TRAIN), "test_sha256": sha(TEST),
             "n_valid_examples": len(examples), "arms": {}, "models": []}
    seen_models: dict[tuple[str, str], dict] = {}
    for arm_dir in sorted(STAGE3.glob("TIGER_2018_*")):
        arm = arm_dir.name
        gens = generations(arm)
        audit["arms"][arm] = {"generations": [
            {"generation": gen["generation"],
             "sid_sha256": gen["block"].get("sid_sha256"),
             "stage2_run_id": gen["block"].get("stage2_run_id"),
             "recall10": gen["block"].get("test_recall@10")} for gen in gens]}
        for gen in gens:
            block = gen["block"]
            run_id = block.get("stage2_run_id")
            sid_sha = block.get("sid_sha256")
            key = (run_id, sid_sha)
            entry = seen_models.setdefault(key, {"arm": arm, "run_id": run_id, "sid_sha256": sid_sha,
                                                 "generations": [], "block": block})
            entry["generations"].append({"generation": gen["generation"],
                                         "recall10": block.get("test_recall@10"),
                                         "recall5": block.get("test_recall@5"),
                                         "ndcg10": block.get("test_ndcg@10"),
                                         "n_eval": block.get("n_eval")})
    rows_metric = {}
    table = []
    for key, entry in sorted(seen_models.items(), key=lambda kv: (kv[1]["arm"], kv[0][0])):
        block = entry["block"]
        result = RUNS / entry["run_id"] / entry["arm"] / "result"
        sid = result / "item_sids.json"
        checks = {}
        for name, path_field, hash_field in (
                ("sid", "sid_path", "sid_sha256"),
                ("checkpoint", "stage2_checkpoint", "stage2_checkpoint_sha256"),
                ("export_manifest", "stage2_export_manifest", "stage2_export_manifest_sha256"),
                ("archive_binding", "archive_binding", "archive_binding_sha256")):
            path = Path(block[path_field]).resolve()
            actual = sha(path) if path.is_file() else None
            checks[name] = {"path": str(path), "exists": path.is_file(),
                            "match": actual == block.get(hash_field)}
        source = Path(block["stage2_source_tree"]).resolve()
        checks["source"] = {"path": str(source), "exists": source.is_dir()}
        config = block.get("stage3_input_config", {})
        checks["dataset_ok"] = str(config.get("dataset_path", "")).rstrip("/").endswith(
            "results/stage0_build_parquet_2018")
        entry["checks"] = checks
        entry["four_piece_complete"] = all(
            [checks[name]["exists"] and checks[name]["match"] for name in
             ("sid", "checkpoint", "export_manifest", "archive_binding")]
            + [checks["source"]["exists"], checks["dataset_ok"]])
        canonical = max(entry["generations"], key=lambda gen: gen["generation"])
        entry["canonical_generation"] = canonical["generation"]
        entry["duplicate_generations"] = [gen for gen in entry["generations"]
                                          if gen["generation"] != canonical["generation"]]
        canonical_block0 = json.loads((STAGE3 / canonical["generation"]).read_text())
        cfg = canonical_block0.get("stage3_input_config", {})
        protocol_keys = {"num_epochs": cfg.get("num_epochs"), "seed": cfg.get("seed"),
                         "batch_size": cfg.get("batch_size"), "infer_size": cfg.get("infer_size"),
                         "codebook_size": cfg.get("codebook_size"), "sid_length": cfg.get("sid_length"),
                         "beam_size": cfg.get("beam_size"), "dataset_name": cfg.get("dataset_name"),
                         "completed": canonical_block0.get("stage3_completed_epochs"),
                         "world_size": canonical_block0.get("stage3_world_size")}
        entry["protocol"] = protocol_keys
        entry["protocol_comparable"] = bool(
            protocol_keys["num_epochs"] == 150 and protocol_keys["completed"] == 150
            and protocol_keys["seed"] == 42 and protocol_keys["batch_size"] == 4096
            and protocol_keys["infer_size"] == 512 and protocol_keys["codebook_size"] == [256, 256, 256, 1]
            and protocol_keys["sid_length"] == 4 and protocol_keys["beam_size"] == 20
            and protocol_keys["dataset_name"] == "Amazon_2018_Instruments")
        if not entry["four_piece_complete"]:
            continue
        rows_metric[key] = load_sid(sid, N_ITEMS, (256, 256, 256))
        canonical_block = json.loads((STAGE3 / canonical["generation"]).read_text())
        metrics = lm.validation_metrics(rows_metric[key], examples)
        cat = lm.catalogue_metrics(rows_metric[key])
        table.append({
            "arm": entry["arm"], "run_id": entry["run_id"],
            "P": float(metrics["l1_positive_hit_rate"]),
            "N": float(metrics["l1_negative_hit_probability"]),
            "C": float(cat["l3_collision"]),
            "hard_er": float(metrics["l1_hard_er"]),
            "l2_pos": float(metrics["positive_hit_rates_by_level"][1]),
            "l3_pos": float(metrics["positive_hit_rates_by_level"][2]),
            "enrich_bits": (float(metrics["conditional_log_enrichment_bits"])
                            if isinstance(metrics["conditional_log_enrichment_bits"], float) else None),
            "distinct_l2": int(cat["distinct_l2_prefixes"]),
            "distinct_l3": int(cat["distinct_l3_triples"]),
            "recall10": float(canonical_block["test_recall@10"]),
            "recall5": float(canonical_block["test_recall@5"]),
            "ndcg10": float(canonical_block["test_ndcg@10"]),
            "n_eval": canonical_block.get("n_eval"),
            "canonical_generation": canonical["generation"],
            "duplicates": len(entry["duplicate_generations"]),
            "sid_sha256": entry["sid_sha256"],
            "four_piece_complete": entry["four_piece_complete"],
            "protocol_comparable": entry["protocol_comparable"],
        })
    audit["models"] = [{**{k: v for k, v in entry.items() if k != "block"},
                        "recall10": entry["generations"][0]["recall10"] if entry["generations"] else None}
                       for key, entry in sorted(seen_models.items(), key=lambda kv: kv[1]["arm"])]
    df = pd.DataFrame(table)
    metrics_list = ["P", "N", "C", "hard_er", "l2_pos", "l3_pos", "enrich_bits", "ndcg10"]

    def correlations(frame: pd.DataFrame) -> dict:
        out = {}
        y_values = frame["recall10"].to_numpy(dtype=float)
        for metric in metrics_list:
            x_values = frame[metric].to_numpy(dtype=float)
            if np.isnan(x_values).any():
                out[metric] = {"status": "NA"}
                continue
            rho, p_rho = stats.spearmanr(x_values, y_values)
            r, p_r = stats.pearsonr(x_values, y_values)
            loo = []
            for index in range(len(x_values)):
                keep = np.arange(len(x_values)) != index
                rho_l, _ = stats.spearmanr(x_values[keep], y_values[keep])
                loo.append(float(rho_l))
            out[metric] = {"spearman": float(rho), "spearman_p": float(p_rho),
                           "pearson": float(r), "pearson_p": float(p_r),
                           "loo_spearman": loo, "loo_sign_stable": bool(
                               all(v >= 0 for v in loo) or all(v <= 0 for v in loo))}
        return out

    df_all = df
    df_queue = df[df["protocol_comparable"]]
    audit["table_all"] = table
    audit["table"] = df_queue.to_dict(orient="records")
    corr_all = correlations(df_all)
    corr = correlations(df_queue)
    audit["correlations_all_complete"] = corr_all
    audit["correlations"] = corr
    audit["n_models_all"] = len(df_all)
    audit["n_models"] = len(df_queue)
    r2 = json.loads((OUT / "R2_AUDIT_308.json").read_text()) if (OUT / "R2_AUDIT_308.json").is_file() else {}
    matches = r2.get("matches", {})
    archived = {}
    for label, hits in matches.items():
        for hit in hits:
            archived[hit["sid_sha256"]] = hit["number"]
    for record in table:
        record["r2_number"] = archived.get(record["sid_sha256"])
    audit["r2"] = {"numbers": r2.get("numbers"), "objects": r2.get("objects"),
                   "archived_sids": archived}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for axis, metric, label in ((axes[0], "P", "L1 positive hit rate (P)"),
                                    (axes[1], "l2_pos", "L2 positive retention")):
            x = df[metric].to_numpy(dtype=float)
            y = df["recall10"].to_numpy(dtype=float)
            axis.scatter(x, y, color="tab:blue", zorder=3)
            for xi, yi, name in zip(x, y, df["arm"]):
                axis.annotate(name.replace("TIGER_2018_", ""), (xi, yi),
                              textcoords="offset points", xytext=(4, 4), fontsize=8)
            axis.set_xlabel(label)
            axis.set_ylabel("Stage3 test Recall@10")
            axis.grid(alpha=0.3)
            axis.set_title(f"n={len(x)} models (2018, same protocol)")
        fig.tight_layout()
        fig.savefig(OUT / "SCATTER_308.png", dpi=150)
        fig.savefig(OUT / "SCATTER_308.svg")
        plt.close(fig)
        audit["scatter"] = ["SCATTER_308.png", "SCATTER_308.svg"]
    except Exception as error:  # noqa: BLE001 - plotting is optional
        audit["scatter_error"] = repr(error)
    (OUT / "AUDIT_308.json").write_text(json.dumps(audit, indent=1, default=str))
    df.to_json(OUT / "TABLE_308.json", orient="records", indent=1)
    print(df.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print()
    print("=== all complete models (n=%d) ===" % len(df_all))
    for metric in metrics_list:
        record = corr_all[metric]
        if record.get("status") != "NA":
            print(f"{metric:8s} spearman {record['spearman']:+.3f} p={record['spearman_p']:.4f} "
                  f"pearson {record['pearson']:+.3f} loo {[round(v,2) for v in record['loo_spearman']]} "
                  f"stable={record['loo_sign_stable']}")
    print()
    print("=== protocol-comparable main queue (n=%d) ===" % len(df_queue))
    for metric in metrics_list:
        record = corr[metric]
        if record.get("status") != "NA":
            print(f"{metric:8s} spearman {record['spearman']:+.3f} p={record['spearman_p']:.4f} "
                  f"pearson {record['pearson']:+.3f} loo {[round(v,2) for v in record['loo_spearman']]} "
                  f"stable={record['loo_sign_stable']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
