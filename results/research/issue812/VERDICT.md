# Issue #812 verdict

**FAIL (Stage3 recall), all artifact and protocol gates PASS.**

| item | verdict |
|---|---|
| C1 lock: tree `5139c87844`, model 4/4 byte-identical, target `87ebc61b…` = sidecar | PASS (`C1_LOCK.json`) |
| C2 Stage2: 4-rank DDP, per-rank 1024, global 4096, 1000/1000 epochs, seed 42, exit 0 | PASS (`stage2_metrics.json`) |
| C2 SID diagnostics: L1/L2/L3 `0.975307/0.363334/0.045757`; occupancy `[245,256,256]`; `l1_hard_er 18.4592`; P/N `0.105401/0.005710`; kernel drift `0.0` | PASS |
| C3 SID gate: `allow=true`, collision `0.0457569 < 0.40`, quant error `0.066088`, effective rank `4.77638` | PASS (`C3_SID_QUALITY.json`) |
| C4 Stage3: 4-rank DDP, batch 1024/rank, 150/150 epochs, seed 42, beam 20, in-test trace, `rank_mismatches=0` | PASS |
| C5 Stage4: `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 six-piece archive `r2:genrec/420/` (52 files) and ledger | PASS (`R2_UPLOAD.log`) |
| C6 hits@10 / Recall@10 / NDCG@10 | **2,120 / 24,772; 0.0855804941; 0.0636004290** |
| C6 gate `test_R@10 > 0.065` (§25) | **PASS** (0.08558) |
| C6 frozen #719 mean gate (2,234.33 hits, strict `>`) | **FAIL**: −114.33 hits |
| C6 vs v16 / v9 / #729 | −114 / −146 / −162 hits |
| Independent recomputation | `match=true`; SID-chain `PASS` (`REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`) |

## Decision

The issue's Stage2/3/4 execution and artifact contracts are complete. The experimental result is
negative: the v17 target lost 114 hits vs v16 and 146 vs v9, despite the intended kernel field
(`alpha 7.65e-8`, `norm_weight 7.29e-9`, enhanced share 49.44%). SID conditional enrichment dropped
from `2.3989` to `0.9941` bits and L3 collision rose from `0.042129` to `0.045757`, so the target
shift degraded prefix structure rather than improving ranking. H4 is **REFUTED**. Per §19g this
single frozen run is the verdict: no rerun, no tuning, no second seed, no follow-up `graphffl` run
from this issue.
