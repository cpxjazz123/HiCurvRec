# Issue #869 REPORT — external tokenizer baselines vs K_geo v23

## 1. Method

Scanned results/stage3_T5Train/*/logs/Amazon_2018_Instruments/*/test_final.json, kept generations with
n_eval=24,772, num_epochs=150 and completed_epochs=150, selected the latest completed generation per
arm, and recorded the R2-ledger-archived generation when its SID differs. Metrics: hits@10
(round(R@10×n_eval)), R@10/R@5, NDCG@10/@5; deltas vs base_rq (2,093), the v23 best (2,497) and the
v23 five-arm mean (2,372.80).

## 2. Results

16 rows (base_rq + ten external baselines + five v23 arms); the archive-vs-latest differences are
listed explicitly in the markdown note (e.g. LETTER 1,704 latest vs 2,533 archived; CoST 2,283 vs
1,567; QuaSID 2,383 vs 1,845).

## 3. Verdict

A reproducible same-protocol comparison table, with both the current HEAD finals and the archived
generations exposed; 3 passed.
