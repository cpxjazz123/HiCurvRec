# Issue #822 run log

Issue: 【图结构监督迭代】授权 K_geo v18（5/5）graphffl 有向扩展完整实跑 Stage2/3/4 全链（锁定 SHA 5c49b1aa7d）.
Body sha256 `5a45482d1df721a4ec4d9d19978da9137007ef72535d707d8bb48491aaffdf37`.
INFRA_MODE: **FROZEN** — run the frozen pipeline; mechanism, model and target are locked.

Locked implementation: `5c49b1aa7d` (code commit `c0a6a67a7a`).
Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq`.
Frozen target: `results/research/issue820/graphffl_geokernel_v18_coords.npz`
sha256 `218fe7c174a8ebb25594153c1e18b17837a1b8e3b9970bba93b51bc9bf267677`.

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | tree equals `5c49b1aa7d`/`c0a6a67a7a`, model zero diff, target SHA matches `target_identity.json` |
| C2 | Stage2 4-GPU DDP, world 4, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42; four rank logs; SID SHA, L1/L2/L3 collision, occupancy, P/N/C, non-null `l1_hard_er`, kernel drift `0.0` |
| C3 | `sid_quality` gate exact values; refusal stops the chain |
| C4 | clean 4-card Stage3, per-rank 1024 (global 4096), 150 epochs, seed 42, beam 20, in-test trace; `archive_binding`/sha, `stage3_checkpoint_sha256`, `predictions/`, `decode_trace.npz`, manifest, table, meta, `rank_mismatches=0` |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger |
| C6 | 24,772-row hits/R@10/NDCG@10; paired deltas/swaps vs #700 mean 2,279.00, #683 2,321, #774 2,437, base_rq 2,093, R2 163 2,550, R2 123 2,566; L1/L2/L3/full first-loss; L2\|L1, L3\|L2; independent recompute; five-motif summary |

## Execution

| step | command / entry | result |
|---|---|---|
| C1 | `git diff --stat 5c49b1aa7d -- <tree>`; model `cmp`; target sha256 | tree diff empty, model 4/4 identical, target `218fe7c1…` |
| C2 | `stage2_start` → `stage2_c4e58baa48ca4667ad2296d2e07b5380` | exit 0, 1000/1000, world 4, per-rank 1024, global 4096; SID `be314234…`; L1/L2/L3 `0.974602/0.269099/0.023181`; occupancy `[252,256,256]`; `l1_hard_er=14.006158`; kernel drift `0.0` (`stage2_metrics.json`) |
| C3 | `sid_quality.py <run>/result/item_sids.json` | `allow=true`, collision `0.023181 < 0.40`, quant error `0.110971` (warning, diagnostic), effective rank `7.784307`, warnings `["quantisation error … above 0.100"]` (`C3_SID_QUALITY.log`) |
| C4 | `stage3_start` | launched pid `3971190`, archive binding `0d5d6bb6…`, protocol ok (`NUM_EPOCHS=150`, `NO_EVAL=True`, `SEED=42`, `BEAM_SIZE=20`) |
| C4 | generation `Dec-07-2026_20-40-09` | finished: world 4, per-rank 1024, global 4096, 150/150, seed 42, beam 20, `rank_mismatches=0`; `test_R@10=0.09308897`, NDCG@10 `0.06982605`, hits `2306`; checkpoint `fe765977…`; boundary `0d5d6bb6…`; trace/manifest/table present (`C4_EVIDENCE.json`) |
| C5 | `stage4_audit` + `upload_stage3.py` | audit `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T094906Z.json`); **`r2:genrec/422/`** (51 files, ledger updated) |
| C6 | `analyze_stage3.py` + `replay_reduction.py` | 2,306 hits (`0.09308897`); #700 mean `2,279.00` **+27 PASS**; vs #700 R1/R2/R3 `−1/+100/−18`, #683 `−15`, #774 `−131`, base_rq `+213`, R2 163 `−244`, R2 123 `−260`; first-loss `13457/7799/559/651`, `L2|L1=0.31074`, `L3|L2=0.84101`; replay `match=true`, SID chain `PASS`; five-motif summary recorded |

## Timing

- Stage2 (smoke + 1000 epochs): 20:33 → 20:35 (~2.5 min).
- Stage3 (cold start + 150 epochs + final test/trace): 20:36:16 → 20:48:20 (~12 min).
- Analysis + replay + Stage4 + R2: 20:49 → 20:51 (~2 min).
- Total ≈ 19 min, inside the 100-minute budget; no repeated training.
