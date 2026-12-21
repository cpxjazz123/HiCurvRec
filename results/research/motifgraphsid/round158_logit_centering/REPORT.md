# Round 158 report: G10 per-view logit centering

## Mechanism and target

- G10 keeps G7 objective (`L_global_pearson + L_local_contrastive/log(N-1)`), uniform-init frozen projections, per-item attention, and removes G9's KL loss.
- Adds hard per-view mean-centering of attention scorer logits over items where each view is valid before masked softmax (`center_logits_per_view=True`), no extra weight.
- Target `rq2_G10_logit_centering`: sha256 `2a04ecb06aec8d193324a09b9f66471e7f62e44b49c6deb0a22370d1a59752c9`; digest `130f6f4ffb2547801169bd2326e02452cb2c41bc58bc567655680ca1df805bf8`; two independent MCP runs bitwise identical.
- Uniform init exact equal `true`; adaptive init exact equal `true`; projections unchanged `true`; attention_kl_weight `0.0`; initial loss `1.24581664`, final `1.24296022`.
- Attention effective means: P4 `0.341061`, K1,3 `0.341560`, C4 `0.317379`; support means P4 `0.324965`, K1,3 `0.342022`, C4 `0.333013`; scorer norms P4 `2.3399`, K1,3 `6.4790`, C4 `3.6016` (not shrunk vs G7).

## Structure, target and SID diagnostics

| Metric | G_uniform | G7 | G9 | **G10** |
|---|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.2971 | 27.4247 | **27.6852** |
| Valid JSD Pearson | 0.413085 | 0.416073 | 0.415097 | **0.415123** |
| Valid JSD Spearman | 0.387129 | — | 0.388765 | **0.389451** |
| Valid JSD top-10 overlap | 0.056903 | 0.056333 | 0.055980 | **0.055492** |
| Same-anchor valid hierarchy joint | 0.360547 | 0.363281 | 0.358203 | **0.356641** |
| Stage5 validation top-1 target hits delta | — | +0.2102 pp | +0.0323 pp | **+0.1051 pp, p=1.06e-04** |
| Stage5 validation top-5 target hits delta | — | +0.3517 pp | +0.1941 pp | **+0.2830 pp, p=5.42e-10** |
| Stage5 validation top-10 target hits delta | — | +0.2022 pp | -0.0081 pp | **+0.1738 pp, p=1.50e-04** |
| Target overlap@10 vs G_uniform | — | 0.809706 | 0.911409 | **0.848095** |
| L1 distinct codes | 52 | 59 | 54 | **64** |
| L2 distinct prefixes | 4072 | 4290 | 4235 | **4380** |
| L3 distinct triples | 9444 | 9414 | 9424 | **9474** |
| L3 collision | 0.048176 | 0.051199 | 0.050191 | **0.045152** |
| L1 hard ER | 0.796989 | 0.784071 | 0.796706 | **0.799814** |
| Conditional G3 bits | 1.758423 | 1.697174 | 1.686215 | **1.632713** |

- G10 achieves the highest target effective rank (`27.6852`) and lowest L3 collision (`0.045152`) among recent variants, with strong validation target hits, but fragments L1 codes (`64`) and lowers conditional G3 (`1.6327`).

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G7 (previous best adaptive) | 0.079889 | 0.100153 | 0.066840 | 0.073358 |
| G9 (attention KL anchor) | 0.081180 | 0.100315 | 0.067826 | 0.073987 |
| **G10 (logit centering)** | **0.079202** | **0.099346** | **0.066560** | **0.073046** |

- G10 trails G9 by `-0.0969 pp` R@10 and G_uniform by `-0.1776 pp` R@10; it also trails G7 (`-0.0807 pp`) and G3 (`+0.1373 pp` over G3).
- G10 layer hits: L1 `21069` (first loss `3703`), L2 `5014`, L3 `3149`, full `2461`; L2|L1 `0.2380`, L3|L2 `0.6280`; checkpoint sha256 `c598ee75948cd8929664baa84c5e9fbcb3125c4fdd5049547c5a3c7712b79b0e`.

## Verification

- Stage5 runtime suite: `40 passed` (`stage5_suite.log`); focused G10 tests `23 passed` (`tdd_green.log`).
- G10 candidate tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_b539ff5125ce4de5a07cd5deda426337`, SID sha256 `6820ee3aa457fcf39f856594b76e6e0ee9211cc491934476f5b01dbbb90bb5e9`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G10_logit_centering_rq/TIGER_2018_motifgraphsid_G_uniform_rq/2a04ecb06aec_615be08d3c01/collect.json`.

## Interpretation

- H158-1 refuted: hard per-view logit centering improves target validation and L3 collision but loses T5 (`R@10 0.099346`, `-0.0969 pp` vs G9) and worsens L1 fragmentation/conditional G3 despite higher effective rank.
- H158-2 supported: G9's gain is not explained by global mean logit shift alone; the KL anchor's global shrinkage of scorer deviation/norm is the effective ingredient. G10's larger scorer norms and L1 distinct `64` support this.
- Next G11: fix attention weights to uniform over available views for the 6,826 non-relation-support items (unsupervised rows), while retaining G7/G9-style learned per-item attention only on the 3,087 relation-support items; test whether removing unsupervised attention drift recovers uniform-like SID geometry while preserving supervised adaptive signal.
