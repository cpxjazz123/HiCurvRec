# Issue #848 RUN_LOG

- issue #848(body sha256 `b1837734…`);锁定 SHA `a29c6a4015`;INFRA_MODE FROZEN;树零 diff。
- 计划:Stage2 → C3 gate → Stage3(in-test trace)→ Stage4 → R2 → 配对报告 → 关闭。

## Stage2 (done)

- run `stage2_bd6f081ec34c49bb968de9fcb4b30b71`; smoke PASS; 4-rank DDP, per-rank 1024, global 4096, 1000/1000, exit 0.
- SID `0679167b04acbfec159b6f935f8827045a212bd0ad5d7853f4f5ddd79cfb62c4`.
- metrics: `l1_hard_er 11.2370`, collisions `0.974400/0.268494/0.024995`, occupancy `[254,256,256]`, P/N `0.058978/0.005249`, C `2.86964`, kernel drift **0.0**.
- C3 gate allow=true (warning: quant 0.1099 > 0.100; rank 7.736 < 8); binding `fee20519…`; layer record `b237fad9…`.

## Stage3 / Stage4 / analysis / R2 (done)

- Stage3 `Dec-08-2026_02-23-32` completed: hits **2,292** (R@10 0.092524), R@5 0.075044,
  NDCG@10 0.069756, NDCG@5 0.064159; checkpoint `3e815650…`; rank mismatches 0.
- Paired: −15/+86/−32 vs #700 seeds (mean +13); −14 vs v18; −145 vs v9; −29 vs #683; +199 vs base_rq;
  −258/−274 vs R2 163/123.
- First loss L1/L2/L3/full `13,600/7,493/691/696`; L2|L1 0.329305; L3|L2 0.812177.
- Stage4 PASS (`archive_ready=true`, `issues=[]`); replay PASS (`reduction_match=true`, `sid_chain=PASS`).
- R2 dry-run: `r2:genrec/433/`, 51 files; upload run (see `R2_UPLOAD.log`).
