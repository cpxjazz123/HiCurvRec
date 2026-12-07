# Issue #832 RUN_LOG

- issue: #832(body sha256 `815a4b7d…`),锁定 SHA `bc4b9b9177`
- INFRA_MODE: FROZEN;机制代码零改动(树与锁定 SHA 逐字节一致)
- 计划:Stage2(4 卡,1000 epochs)→ C3 gate → Stage3(150 epochs,in-test trace)→ Stage4 → R2 → 对照报告
- 本文件随每个阶段追加命令、日志路径、退出码与耗时。

## Stage2 (done)

- dispatch `stage2_aae8c32cff0a42d181fca7d08f3d82cd`; smoke PASS; 4-rank DDP, per-rank 1024, global 4096, 1000/1000 epochs, exit 0 (`completion_receipt.json`).
- SID `b512cb79cef4a7184112e84b187630eed477ec40f668b1173a6cf4dd06da2097` (export check: rewritten from checkpoint, `tokens_match=true`, 81 items rotated from the live export).
- metrics (`stage2_metrics.json`, canonical record written BEFORE Stage3): `l1_hard_er=19.1359`, collisions `0.975509 / 0.349022 / 0.041322`, occupancy `[243,256,256]`, P/N `0.110609 / 0.005780`, conditional enrichment `1.38293`, kernel drift **0.0**.
- early real-entry fix: `GW.WedgeTarget` rejected the target built with graphcoord's stale item hash; rebuilt with `GW.ITEMS_SHA256` (sha `e867f776…`), tests 54 passed, commit `2b8054c585`. Mechanism math unchanged.

## C3 gate

- `sid_quality`: **allow=true**, collision `0.041322 < 0.40`; warnings: quant_error `0.13167` (>0.100), effective_rank `11.5568` (>8.0) — diagnostics per §89, not blocking.

## Stage3

- `stage3_start`: pid 3765676, 4-rank DDP, protocol frozen (150 epochs, NO_EVAL=True, SKIP_TEST=False, seed 42, beam 20), archive binding allow (sha `497973e8…`), layer record reused (`d5376472…`).
- run dir: `results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v21_rq/`.
