# MotifGraphSID v52 Diagnostic Report — Readout-Loss SID Hierarchy and L1 Coherence

## Scope and leakage boundary

- **Diagnostic-only**; no formal Stage2/Stage3 training this round.
- Reference built only from `results/stage0_build_parquet_2018/valid.parquet`
  (`sha256=c6d90d58435f0eac148ce88588de80557becaa8c6413859a67eed0a7c7d7180d`).
  `test.parquet` is never read; training-fusion events are not used for reference/evaluation.
- Validation rows 24,772; directed next-item transitions 156,609; unique anchors 9,913;
  reference-supported items 9,913; common reference-supported items across all candidates **9,885**.
- Candidates: v3, v38, v41, v50, v51. v50/v51 use a byte-identical copy of the v41 target
  (`4e829b73...`, digest `e4479b62...`), differing from v41 only in RQ-VAE structure-distillation
  readout loss: v50 pure c=1 Lorentz tangent-chart distance, v51 symmetric 0.5 Huber_delta1 +
  0.5 Lorentz tangent distance.
- Machine-readable output: `V52_DIAGNOSTIC_READOUT_LOSS_HIERARCHY.json`
  (deterministic repeated-run SHA256 `9ba59753a78caabd7d4302951db81e98eb0f1a08aab4cfa3f69b9ebfa6226a8b`).

## Core summary

| candidate | L1/L2/L3 groups | pair_fraction L1/L2/L3 | edge_capture@10 L1/L2/L3 | enrichment@10 L1/L2/L3 | mode gap L1/L2/L3 | Stage2 L3 coll. | L1 pos hit | Stage3 R@10 | Stage3 NDCG@10 | Stage3 L1 hits | L1 first-loss frac | L2\|L1 | L3\|L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | 46/4265/9446 | .035338/.000506/.000016 | .1607/.0065/.0004 | 4.549/12.939/23.473 | .00549/.00668/.00542 | .044346 | .19203 | .104109 | .075952 | 21911 | .1155 | .2321 | .6476 |
| v38 | 141/6660/9610 | .011638/.000178/.000009 | .0876/.0037/.0002 | 7.523/20.526/21.281 | .00788/.01022/.00209 | .027918 | .11683 | .104796 | .078136 | 15482 | .3750 | .2746 | .7759 |
| v41 | 138/6545/9553 | .012549/.000263/.000015 | .0897/.0043/.0003 | 7.149/16.466/18.280 | .00775/.00784/.00461 | .033461 | .13023 | .106168 | .077928 | 16048 | .3522 | .2711 | .7699 |
| v50 | 176/7432/9682 | .010010/.000176/.000005 | .0885/.0051/.0001 | 8.845/28.679/26.714 | .00890/.01207/.00148 | .020460 | .11703 | .102656 | .076279 | 13048 | .4733 | .3033 | .7983 |
| v51 | 209/7733/9671 | .008280/.000180/.000006 | .0772/.0046/.0002 | 9.328/25.700/33.063 | .00925/.00983/.00412 | .021669 | .08780 | .100234 | .074355 | 11869 | .5209 | .3240 | .8201 |

`L1 first-loss frac` = `L1_first_loss / n_eval(24772)`; `L2|L1` and `L3|L2` are Stage3
conditional hit ratios reconstructed from `test_final.json` layer_hits.

## Survival of v41 SID hierarchy in v50/v51

| candidate | level | v41 pair survival in candidate | candidate pair precision vs v41 | NMI vs v41 | ARI vs v41 | v41 ref-edge survival@10 | v41 ref-edge survival@100 | edge_capture delta@10 (pp) | mode-gap delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v50 | L1 | **0.3093** | 0.3878 | — | — | **0.5948** | 0.5592 | -0.120 | +0.00115 |
| v50 | L2 | 0.0684 | 0.1020 | — | — | 0.1355 | 0.1213 | +0.073 | +0.00423 |
| v50 | L3 | 0.1004 | 0.2934 | — | — | 0.1429 | 0.1275 | -0.014 | -0.00314 |
| v51 | L1 | **0.2611** | 0.3960 | — | — | **0.5335** | 0.4938 | **-1.252** | +0.00151 |
| v51 | L2 | 0.0724 | 0.1058 | — | — | 0.1752 | 0.1255 | +0.029 | +0.00199 |
| v51 | L3 | 0.1361 | 0.3627 | — | — | 0.0714 | 0.1422 | -0.009 | -0.00049 |

(Exact NMI/ARI values by level are in the JSON; e.g. v50 vs v41 L1 pair survival is only 30.9%
and v51 only 26.1%.)

## Findings

1. **The readout loss, not target geometry, causes the Stage3 drop.** v41, v50 and v51 share a
   byte-identical target: Stage4 validation top10 is identical (`1485` hits), target overlap is
   `1.0`, effective rank `24.60`. Yet v50/v51 reduce Stage3 R@10 from `0.106168` to `0.102656` /
   `0.100234` (−0.351pp / −0.593pp) and NDCG@10 from `0.077928` to `0.076279` / `0.074355`.
2. **The dominant Stage3 degradation is at L1, not L2/L3.** L1 layer hits fall from `16048` (v41)
   to `13048` (v50) / `11869` (v51); L1 first-loss fraction rises from `0.3522` to `0.4733` /
   `0.5209`. Conditional continuation ratios rise (`L2|L1` 0.303/0.324 vs 0.271; `L3|L2` 0.798/0.820
   vs 0.770), meaning when Stage3 guesses L1 correctly, deeper residual tokens are relatively easy;
   the loss is failure at the coarse L1 decision.
3. **Hyperbolic readout losses reshuffle the L1 partition.** L1 distinct groups increase from 138
   (v41) to 176 (v50) / 210 (v51), while L1 max bucket increases from 342 to 485 / 447. Only 30.9% /
   26.1% of v41 same-L1-prefix pairs survive; only 59.5% / 53.3% of v41 reference-captured top-10
   L1 edges remain captured; candidate L1 pair precision vs v41 is only 38.8% / 39.6%.
4. **Low L2/L3 collision is real but misleading for Stage3.** v50/v51 reach L2 collision 0.2487 /
   0.2180 and L3 collision 0.02046 / 0.02167 (vs v41 0.3379 / 0.03346), and higher L1 enrichment@10
   (8.845 / 9.328 vs 7.149) because L1 becomes finer. However Stage2 `l1_positive_hit_rate` drops
   from 0.13023 (v41) to 0.11703 (v50) / 0.08780 (v51), and L1 tokens become less semantically usable
   for Stage3. The Stage2 `sid_quality` warnings for v50/v51 (`quant_error` 0.463 / 0.377 vs band
   0.035–0.100; effective rank 17.64 / 17.89 vs limit 8.0) corroborate representation over-compression.
5. **v52-vs-v41 hierarchy differences are not a simple "L3 over-separation" story.**
   v50 has the *highest* L2 mode gap (`.01207`) and the *lowest* L3 mode gap (`.00148`), whereas v51
   has L3 `.00412` close to v41 `.00461`; both still lose Stage3 R@10. The shared signal across
   v50/v51 is loss of v41 L1 partition coherence and increased L1 first-loss.
6. **v3's coarse L1 behaves differently.** v3 has only 46 L1 groups, L1 pair_fraction `.0353`, L1
   edge capture@10 `.1607` but lowest L1 enrichment `4.549`, and L1 first-loss fraction `.1155`
   (L1 is easy/coarse); Stage3 failures shift to L3 (`L3|L2=.6476`). v41's mid-granularity L1 (138
   groups, enrichment 7.149, max bucket 342) balances L1 predictability and residual compression;
   v50/v51 overshoot toward finer/unbalanced L1 (176/210 groups, max bucket 447–485).

## Implication for next mechanism

- Applying a Lorentz distance to the **full cumulative readout** pulls the whole RQ-VAE representation
  including level-1 code usage, producing over-compressed L2/L3 codes but fragmented L1 semantics.
- The next test should keep the exact v41 Huber supervision on the full cumulative readout (preserving
  L1/Q1 behavior) and apply hyperbolic tangent-chart geometry **only to the residual readout levels
  2 and 3**, with level-1 contribution detached from the residual target. See
  `HYPERBOLIC_MECHANISM_v53.md`.

## Reproduction

```bash
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
  results/research/motifgraphsid/diagnose_v52_readout_loss_hierarchy.py
```

Outputs:
- `results/research/motifgraphsid/V52_DIAGNOSTIC_READOUT_LOSS_HIERARCHY.json`
- `results/research/motifgraphsid/V52_DIAGNOSTIC_REPORT.md`
- `results/research/motifgraphsid/HYPERBOLIC_MECHANISM_v53.md`
