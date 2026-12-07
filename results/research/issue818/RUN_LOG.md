# Issue #818 run log

Issue: 【图结构监督迭代】授权 K_geo v18（4/5）graphrecip 完整实跑 Stage2/3/4 全链（锁定 SHA c6efe6e8d4）.
Body sha256 `76c8ec3ab1f25de8a0563e8ce610f1086fe355e1dde94efb2d66668c929bd1d4`.
INFRA_MODE: **FROZEN** — the issue authorizes running the frozen pipeline, not building/fixing
public infra. The mechanism, target and model files are locked; no tuning, no multi-seed, no ablation.

Locked implementation: `c6efe6e8d4` (code commit `7c4aff4745`).
Arm: `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq`.
Frozen target: `results/research/issue815/graphrecip_geokernel_v18_coords.npz`
sha256 `76d36667222d73f79f7d782993f9f693085b7cb640547d43e2d0f13f4e50e03b`.

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | tree equals locked SHA, `model/*.py` zero diff vs copy source, target SHA matches `target_identity.json` |
| C2 | Stage2 4-GPU DDP `world=4`, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`; four rank logs; SID SHA-256, L1/L2/L3 collision, per-level occupancy, P/N/C, non-null `l1_hard_er`, kernel drift `0.0` |
| C3 | existing `sid_quality` gate prints `allow` and exact values; refusal stops the chain |
| C4 | clean Stage3 MCP 4-card DDP, per-rank 1024 (global 4096), 150 epochs, seed 42, beam 20, in-test trace; record `archive_binding`/sha, `stage3_checkpoint_sha256`, `predictions/`, `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv`, `meta.json`, `rank_mismatches=0` |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger |
| C6 | 24,772-row `hits@10` / `Recall@10` / `NDCG@10`; paired deltas and row-level swaps vs #719 mean 2,234.33, #729 2,282, v9 2,266, v17 2,120, v16 2,234, v15 2,165, v14 2,191, v13 2,186, base_rq 2,093, R2 163 2,550, R2 123 2,566; L1/L2/L3/full-SID first-loss, conditional L2\|L1 and L3\|L2; independent recompute |

## Execution

| step | command / entry | result |
|---|---|---|
| C1 | `git diff --stat c6efe6e8d4 -- <tree>`; model `cmp`; target sha256 | tree diff empty, model 4/4 identical, target `76d36667…` |
| C2 | `stage2_start` → `stage2_2c13c84902024a6c83c6236c55fb1887` | exit 0, 1000/1000 epochs, world 4, per-rank 1024, global 4096, seed 42; SID `fc7b215c…`; L1/L2/L3 `0.975106/0.379863/0.046664`; occupancy `[247,256,256]`; `l1_hard_er=18.5286`; kernel drift `0.0` (`stage2_metrics.json`) |
| C3 | `sid_quality.py <run>/result/item_sids.json` | `allow=true`, collision `0.046664 < 0.40`, quant error `0.078429`, effective rank `6.5986`, warnings `[]` (`C3_SID_QUALITY.log`) |
| C4 | `stage3_start` (generation `Dec-07-2026_19-47-49`) | finished: world 4, per-rank 1024, global 4096, 150/150 epochs, seed 42, beam 20, `rank_mismatches=0`; `test_R@10=0.09337155`, NDCG@10 `0.06865492`; checkpoint sha `91079668…`; archive binding `e6bfb9de…`; trace/manifest/derived table present |
| C5 | `stage4_audit` + `upload_stage3.py` | audit `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T085801Z.json`); R2 upload see `R2_UPLOAD.log` |
| C6 | `analyze_stage3.py` + `replay_reduction.py` | 2,313 / 24,772 hits = `0.09337155`; vs #719 mean `2,234.33` **+78.67 PASS**; vs v17 `2,120` +193, v16 `2,234` +79, v9 `2,266` +47, #729 `2,282` +31; vs R2 163 `2,550` -237, R2 123 `2,566` -253; replay reduction `match=true`, SID chain `PASS` |
| C5 | `upload_stage3.py … --generation <gen>` | `r2:genrec/421/`, 52 files, ledger updated (`R2_UPLOAD.log`) |
| C6 | canonical §63 record | `results/stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/stage2_metrics/fc7b215c….json` |

## Timing (start→finish)

- Stage2 (smoke + 1000 epochs): 19:37:52 → 19:41:22 (~3.5 min).
- Stage3 (cold start + 150 epochs + final test/trace): 19:43:25 → 19:56:42 (~13.3 min).
- Analysis + replay + R2: 19:58 → 20:01 (~3 min).
- Total ≈ 24 min, inside the 100-minute budget; no repeated training.
