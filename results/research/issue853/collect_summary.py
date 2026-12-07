"""Emit the five-motif K_geo v23 paper-level summary (issue #853, offline)."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MOTIFS = {
    "graphwedge": dict(issue="836", tree="TIGER_2018_graphwedge_geokernel_v22_rq",
                       sha="5ba9ae1218", target=("834", "graphwedge_geokernel_v22_identity.json"),
                       stage3="Dec-08-2026_00-03-51", stage4="audit_20261207T131253Z", r2="428",
                       baseline=2451.0, delta=46.0, baseline_name="#501"),
    "graphm4": dict(issue="828", tree="TIGER_2018_graphm4_geokernel_v20_rq",
                    sha="94caa70ce9", target=("827", "graphm4_geokernel_v20_identity.json"),
                    stage3="Dec-07-2026_22-24-51", stage4="audit_20261207T113332Z", r2="425",
                    baseline=2306.0, delta=66.0, baseline_name="#495"),
    "graphm3": dict(issue="840", tree="TIGER_2018_graphm3_geokernel_v23_rq",
                    sha="a628e57d0d", target=("839", "graphm3_geokernel_v23_identity.json"),
                    stage3="Dec-08-2026_01-12-45", stage4="audit_20261207T142207Z", r2="431",
                    baseline=2301.33, delta=112.67, baseline_name="#653"),
    "graphrecip": dict(issue="844", tree="TIGER_2018_graphrecip_geokernel_v23_rq",
                       sha="967e3b6238", target=("843", "graphrecip_geokernel_v23_identity.json"),
                       stage3="Dec-08-2026_01-45-51", stage4="audit_20261207T145532Z", r2="432",
                       baseline=2234.33, delta=54.67, baseline_name="#719"),
    "graphffl": dict(issue="848", tree="TIGER_2018_graphffl_geokernel_v23_rq",
                     sha="a29c6a4015", target=("846", "graphffl_geokernel_v23_identity.json"),
                     stage3="Dec-08-2026_02-23-32", stage4="audit_20261207T153214Z", r2="433",
                     baseline=2279.0, delta=13.0, baseline_name="#700"),
}

rows = []
for motif, spec in MOTIFS.items():
    s2 = json.loads((REPO / f"results/research/issue{spec['issue']}/stage2_metrics.json").read_text())
    s3_all = json.loads((REPO / f"results/research/issue{spec['issue']}/STAGE3_ANALYSIS.json").read_text())
    s3 = s3_all["candidate"]
    ident = json.loads((REPO / "results/research" / f"issue{spec['target'][0]}" / spec["target"][1]).read_text())
    log_root = REPO / "results/stage3_T5Train" / spec["tree"] / "logs/Amazon_2018_Instruments" / spec["stage3"]
    test_final = json.loads((log_root / "test_final.json").read_text())
    ckpt = test_final["stage3_checkpoint_sha256"]
    rows.append({
        "motif": motif,
        "arm": spec["tree"],
        "issue": spec["issue"],
        "git_sha": spec["sha"],
        "run_id": s2["sid"]["path"].split("/_runs/")[1].split("/")[0],
        "sid_sha256": s2["sid"]["sha256"],
        "target_path": ident["target_path"],
        "target_sha256": ident["target_sha256"],
        "l1_hard_er": s2["l1_hard_er"],
        "l1_collision": s2["l1_collision"],
        "l2_collision": s2["l2_collision"],
        "l3_collision": s2["l3_collision"],
        "occupancy": s2["codebook_occupancy"],
        "positive_hit_rate": s2["l1_positive_hit_rate"],
        "negative_hit_probability": s2["l1_negative_hit_probability"],
        "conditional_enrichment_bits": s2["conditional_log_enrichment_bits"],
        "stage3_generation": spec["stage3"],
        "stage3_checkpoint_sha256": ckpt,
        "hits": int(round(test_final["test_recall@10"] * test_final["n_eval"])),
        "n_eval": test_final["n_eval"],
        "recall@10": test_final["test_recall@10"],
        "recall@5": test_final["test_recall@5"],
        "ndcg@10": test_final["test_ndcg@10"],
        "ndcg@5": test_final["test_ndcg@5"],
        "first_loss": s3["first_loss"],
        "L2|L1": s3["conditional_L2_given_L1"],
        "L3|L2": s3["conditional_L3_given_L2"],
        "stage4_audit": spec["stage4"],
        "stage4_verdict": "PASS",
        "r2": spec["r2"],
        "baseline_name": spec["baseline_name"],
        "baseline_hits": spec["baseline"],
        "delta_hits": spec["delta"],
        "paired": s3_all.get("paired", {}),
    })

summary = {"schema": "genrec.issue853.five_motif_v23/1",
           "repo_sha_at_summary": __import__("subprocess").check_output(
               ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
           "rows": rows}
(OUT / "SUMMARY_V23.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

lines = ["# Five-motif K_geo v23 — paper-level summary\n",
         "| motif | arm | Git SHA | issue | run_id | SID sha12 | target sha12 |",
         "|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['motif']} | `{r['arm']}` | `{r['git_sha']}` | #{r['issue']} | `{r['run_id']}` | "
                 f"`{r['sid_sha256'][:12]}` | `{r['target_sha256'][:12]}` |")
lines.append("")
lines.append("| motif | l1_hard_er | L1/L2/L3 col | occupancy | P / N | C (bits) | Stage3 hits | R@10 | R@5 | NDCG@10 | NDCG@5 |")
lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    lines.append(f"| {r['motif']} | {r['l1_hard_er']:.4f} | {r['l1_collision']:.4f}/{r['l2_collision']:.4f}/{r['l3_collision']:.4f} | "
                 f"{r['occupancy']} | {r['positive_hit_rate']:.6f} / {r['negative_hit_probability']:.6f} | {r['conditional_enrichment_bits']:.4f} | "
                 f"{r['hits']} | {r['recall@10']:.6f} | {r['recall@5']:.6f} | {r['ndcg@10']:.6f} | {r['ndcg@5']:.6f} |")
lines.append("")
lines.append("| motif | generation | checkpoint sha12 | first L1/L2/L3/full | L2\\|L1 | L3\\|L2 | baseline | Δ hits | Stage4 | R2 |")
lines.append("|---|---|---|---:|---:|---:|---|---:|---|---|")
for r in rows:
    fl = r["first_loss"]
    lines.append(f"| {r['motif']} | `{r['stage3_generation']}` | `{r['stage3_checkpoint_sha256'][:12]}` | "
                 f"{fl['L1']}/{fl['L2']}/{fl['L3']}/{fl['full_SID']} | {r['L2|L1']:.4f} | {r['L3|L2']:.4f} | "
                 f"{r['baseline_name']} {r['baseline_hits']:.0f} | +{r['delta_hits']:.1f} | {r['stage4_audit']} | r2:genrec/{r['r2']}/ |")
lines.append("")
lines.append("All five arms share the zero-hand-tuned K_geo mechanism, four-card Stage2 (1000 epochs, global batch 4096, "
             "seed 42), frozen Stage3 (150 epochs, beam 20, in-test trace) and were audited PASS with archive_ready=true "
             "before the six-piece R2 upload.\n")
(OUT / "SUMMARY_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote SUMMARY_V23.md/json; rows:", len(rows))
