# Issue #836 RUN_LOG

- issue #836(body sha256 `d19dce22…`);锁定 SHA `5ba9ae1218`;INFRA_MODE FROZEN;树与锁定 SHA 零 diff。
- 计划:Stage2 → C3 gate → Stage3(in-test trace)→ Stage4 → R2 → 配对报告 → 关闭。

## Stage2 (done)

- run `stage2_78c61f22fc7b4f4cb5f905fdc5f305d6`; smoke PASS; 4-rank DDP, per-rank 1024, global 4096, 1000/1000, exit 0.
- SID `f7d1faf4dc33fce0a0e52db28b19d10311d54157171e851371bbbee4c90de270` (export check: rewritten from checkpoint, 67 items rotated, tokens_match).
- metrics: `l1_hard_er 15.3925`, collisions `0.975106/0.355170/0.041927`, occupancy `[247,256,256]`, P/N `0.091999/0.005977`, C `2.16787`, kernel drift **0.0**.
- C3 gate allow=true (quant 0.13169, rank 11.8205; warnings only).
- binding `a30cee01…`; layer record `32ab1e63…`.

## Stage3 / Stage4 / R2

- `Dec-08-2026_00-03-51`: 150 epochs, seed 42, beam 20, in-test trace, `rank_mismatches=0`.
- hits **2,497** (R@10 0.100799), R@5 0.080656, NDCG@10 0.073361; first loss L1/L2/L3/full `12,474/7,727/1,268/806`; L2|L1 0.371686, L3|L2 0.722599.
- paired: #501 +46 (508/462), v21 +31 (457/426), v11 −72 (380/452), #604 −114, #579 −113, base_rq +404, R2 163 −53, R2 123 −69.
- Stage4 PASS archive_ready issues=[]; replay reduction_match=true sid_chain=PASS.
- R2 `r2:genrec/428/`, 52 files.
