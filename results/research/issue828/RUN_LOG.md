# Issue #828 run log

Issue: 【图结构监督迭代】授权 K_geo v20（2/5）graphm4 完整实跑 Stage2/3/4 全链（锁定 SHA 94caa70ce9）.
Body sha256 `e85c2d1999d1efbc243f452efda56d256916ba3de114cbdca09a4aec2c2d21ae`.
INFRA_MODE: **FROZEN** — run the frozen pipeline; mechanism, model and target are locked.

Locked implementation: `94caa70ce9` (code commit `d63db08036`).
Arm: `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq`.
Frozen target: `results/research/issue827/graphm4_geokernel_v20_coords.npz`
sha256 `7fbf2a332130d6e71c91970933e5879c8a66426acf3ba9eb2d296fb55d638537`.

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | tree equals `94caa70ce9`/`d63db08036`, model zero diff, target SHA matches `target_identity.json` |
| C2 | Stage2 4-GPU DDP, world 4, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42; four rank logs; SID SHA, L1/L2/L3 collision, occupancy, P/N/C, non-null `l1_hard_er`, kernel drift `0.0` |
| C3 | `sid_quality` gate exact values; refusal stops the chain |
| C4 | clean 4-card Stage3, per-rank 1024 (global 4096), 150 epochs, seed 42, beam 20, in-test trace; `archive_binding`/sha, `stage3_checkpoint_sha256`, `predictions/`, trace, manifest, table, meta, `rank_mismatches=0` |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 archive + ledger |
| C6 | 24,772-row hits/R@10/NDCG@10; paired deltas/swaps vs #495 2,306, #663 2,404, v5 2,368, v11 2,340, #553 2,313, base_rq 2,093, R2 163 2,550, R2 123 2,566; first-loss and conditionals; independent recompute; five-motif compatibility if > 2,306 |

## Execution

| step | command / entry | result |
|---|---|---|
| C1 | `git diff --stat 94caa70ce9 -- <tree>`; model `cmp`; target sha256 | tree diff empty, model 4/4 identical, target `7fbf2a33…` |
| C2 | `stage2_start` → `stage2_0ea980d6231c447cbe76278d82c7367e` | exit 0, 1000/1000, world 4, per-rank 1024, global 4096; SID `4982fe4a…`; L1/L2/L3 `0.974602/0.343882/0.036384`; occupancy `[252,256,256]`; `l1_hard_er=13.051929`; kernel drift `0.0`; 786,506 motif edges |
| C3 | `sid_quality.py <run>/result/item_sids.json` | `allow=true`, collision `0.036384 < 0.40`, quant `0.089173` (in band), effective rank `8.123` (warning, diagnostic), warnings `["effective rank 8.12 …"]` |
| C4 | `stage3_start` | launched pid `2250072`, archive binding `d8c4fa68…`, protocol ok (`NUM_EPOCHS=150`, `NO_EVAL=True`, `SEED=42`, `BEAM_SIZE=20`) |
| C4 | generation `Dec-07-2026_22-24-51` | finished: world 4, per-rank 1024, global 4096, 150/150, seed 42, beam 20, `rank_mismatches=0`; `test_R@10=0.09575327`, NDCG@10 `0.07229425`, hits `2372`; checkpoint `a40d50a1…`; binding `d8c4fa68…` |
| C5 | `stage4_audit` + `upload_stage3.py` | audit `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T113332Z.json`); **`r2:genrec/425/`** (53 files, ledger updated) |
| C6 | `analyze_stage3.py` + `replay_reduction.py` | 2,372 hits; #495 `2,306` **+66 PASS**; #663 `2,404` −32; v5 `2,368` +4; v11 `2,340` +32; #553 `2,313` +59; base_rq `+279`; R2 163/123 `−178/−194`; first-loss `12419/7964/1308/709`, `L2|L1=0.35530`, `L3|L2=0.70198`; replay `match=true`, SID chain `PASS`; five-motif compatibility `True` |

## Timing

- Stage2 (smoke + 1000 epochs): 22:18 → 22:21 (~3 min).
- Stage3 (cold start + 150 epochs + final test/trace): 22:22 → 22:33 (~11 min).
- Analysis + replay + Stage4 + R2: 22:33 → 22:37 (~4 min).
- Total ≈ 19 min, inside the 100-minute budget; no repeated training.
