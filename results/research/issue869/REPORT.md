# Issue #869 REPORT — external tokenizer baselines vs K_geo v23

## 1. Method

Scanned results/stage3_T5Train/*/logs/Amazon_2018_Instruments/*/test_final.json, kept generations with
n_eval=24,772, num_epochs=150 and completed_epochs=150, selected the latest completed generation per
arm, and recorded the R2-ledger-archived generation when its SID differs. Roster: `base_rq`, every
canonical external-method tree under `stage2_RQ-VAE/reproduce/` with a completed protocol generation
(21 arms), and the five K_geo v23 arms. `TIGER_2018_hidvae_rq` has no completed `test_final.json`
and is recorded as excluded. Metrics: hits@10 (round(R@10×n_eval)), R@10/R@5, NDCG@10/@5; deltas vs
base_rq (2,093), the v23 best (2,497) and the v23 five-arm mean (2,372.80).

## 2. Results

27 rows = 1 base_rq + 21 external reproduction arms + 5 v23 arms.
- v23: 2,497 / 2,372 / 2,414 / 2,289 / 2,292 (mean 2,372.80, best 2,497).
- External arms: 1,286 (GHRQ-VAE) to 2,422 (ReSID), mean 1,940.24; above base_rq only CoST 2,283,
  QuaSID 2,383, ReSID 2,422, MME-SID 2,188, Guided SID 2,135, QINCo 2,070 and DRQ 2,024.
- The archive-vs-latest differences are listed explicitly in the markdown note (e.g. LETTER 1,704
  latest vs 2,533 archived; CoST 2,283 vs 1,567; QuaSID 2,383 vs 1,845; GHRQ-VAE 1,286 vs 2,103).

## 3. Verdict

A reproducible same-protocol comparison table, with both the current HEAD finals and the archived
generations exposed; 4 passed.
