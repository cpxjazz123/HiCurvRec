# Issue #853 DIAGNOSIS — RQ-VAE alignment-side L1 bottleneck + five-motif v23 close-out

Offline white-box audit of the frozen v23 Stage2 checkpoints (forward/backward on 2,048 valid training items; full-coverage audit loss over all valid items) and the five-motif paper-level summary. **No Stage2/SID export/Stage3/Stage4 run in this issue.**

## 1. Alignment-side audit (frozen v23 checkpoints)

| motif | graph Huber (all valid) | head input | graph→encoder / recon grad | cosine(encoder rec, graph) | codebook graph grad | prefix R² L1 / +L2 / +L3 (full) | level R² L2 / L3 |
|---|---:|---:|---:|---:|---:|---|---|
| wedge | 0.2299 | 32 | 69.7× | -0.729 | 0 (all levels) | 0.2565 / 0.2887 / 0.2982 | 0.0888 / 0.0209 |
| m4 | 0.0827 | 32 | 62.8× | -0.358 | 0 (all levels) | 0.1866 / 0.1992 / 0.2012 | 0.0526 / 0.0100 |
| m3 | 0.0425 | 32 | 59.1× | -0.897 | 0 (all levels) | 0.0883 / 0.0963 / 0.0968 | 0.0438 / 0.0084 |
| recip | 0.0558 | 32 | 12.7× | -0.960 | 0 (all levels) | 0.0766 / 0.0952 / 0.0971 | 0.0825 / 0.0213 |
| ffl | 0.2356 | 32 | 50.5× | -0.826 | 0 (all levels) | 0.0813 / 0.1008 / 0.1069 | 0.0386 / 0.0137 |

Facts, identical in kind on all five motifs:

1. **The head is a single `Linear(32→32)` applied to the cumulative quantized vector**, not to level slices; there is no level-specific readout, so level-resolved supervision needs a model change (forbidden, `model/*.py` zero diff).
2. **The graph loss cannot reach any codebook**: `VQLayer.forward` uses `x_q = x + (x_q - x).detach()`, so every downstream loss (including the graph Huber term) has exactly zero gradient w.r.t. the codebook embeddings (measured 0.0 for L1/L2/L3 on all five). The alignment term shapes the encoder only, through the STE residual path.
3. **The graph gradient on the encoder is not weak**: raw ratio 12.7–69.7× the reconstruction gradient; after the frozen `GRAPH_WEIGHT_MAX=0.02` and the epoch-500→1000 ramp the effective late-training ratio is 1.39× (wedge), 1.26× (m4), 1.18× (m3), 0.25× (recip), 1.01× (ffl).
4. **The two objectives conflict on the encoder**: cosine −0.36 to −0.96 on all five motifs; the graph term is already pushing against the reconstruction direction.
5. **The L1 prefix carries the majority of the target's expressible variance**: L1 alone / full-prefix R² = 86% (wedge), 93% (m4), 91% (m3), 79% (recip), 76% (ffl); the marginal L2/L3 target variance is small (level R² 0.008–0.088). The L1 code is not the target-information bottleneck.
6. **A model-free prefix-resolved alignment is not a viable v25**: building the prefix from codebook lookups has zero encoder gradient (measured 0.0 for all three prefixes on all five motifs); giving the encoder a per-level STE gradient would require changing `model/*.py` (forbidden). A post-hoc prefix loss would train codebooks only — precisely the path the frozen STE detaches — with no established effect on the Stage3 L1 first-loss.

## 2. Hypothesis verdicts

| id | hypothesis | verdict | evidence |
|---|---|---|---|
| H1 | the graph alignment term is under-weighted | **REFUTED** | 12.7–69.7× recon at raw weight; 0.25–1.39× at the frozen late-training weight |
| H2 | codebooks learn the target geometry through the alignment loss | **REFUTED** | exactly 0 gradient to L1/L2/L3 codebooks on all five motifs (STE detaches) |
| H3 | the L1 code lacks target information | **REFUTED** | L1 prefix alone gives 76–93% of the cumulative target R² |
| H4 | graph alignment and reconstruction are compatible objectives | **REFUTED** | encoder-gradient cosine −0.36…−0.96 |
| H5 | a legal model-free prefix alignment can add L1-specific encoder gradient | **REFUTED** | post-hoc prefix loss has zero encoder gradient; per-level STE requires model/*.py changes |
| H6 | the L1 first-loss bottleneck is an alignment-side gradient imbalance | **REFUTED** | gradient magnitude is large, codebooks are unreachable, L1 carries most target variance, and #849 showed the L1 first-loss does not follow target geometry |

## 3. Five-motif K_geo v23 paper-level summary

Full machine record: `SUMMARY_V23.json`; rendered table: `SUMMARY_V23.md`. Key rows:

| motif | arm | Git SHA | SID sha12 | target sha12 | Stage3 hits | R@10 | Stage4 | R2 |
|---|---|---|---|---|---:|---:|---|---|
| wedge | `TIGER_2018_graphwedge_geokernel_v22_rq` | `5ba9ae1218` | `f7d1faf4dc33` | `59a717cc079a` | 2497 | 0.100799 | audit_20261207T131253Z | r2:genrec/428/ |
| m4 | `TIGER_2018_graphm4_geokernel_v20_rq` | `94caa70ce9` | `4982fe4a2dea` | `7fbf2a332130` | 2372 | 0.095753 | audit_20261207T113332Z | r2:genrec/425/ |
| m3 | `TIGER_2018_graphm3_geokernel_v23_rq` | `a628e57d0d` | `2dde0aa605a1` | `d9ae32121a5c` | 2414 | 0.097449 | audit_20261207T142207Z | r2:genrec/431/ |
| recip | `TIGER_2018_graphrecip_geokernel_v23_rq` | `967e3b6238` | `c321a59e24e4` | `e662d6d174a6` | 2289 | 0.092403 | audit_20261207T145532Z | r2:genrec/432/ |
| ffl | `TIGER_2018_graphffl_geokernel_v23_rq` | `a29c6a4015` | `0679167b04ac` | `e2db5b2807ce` | 2292 | 0.092524 | audit_20261207T153214Z | r2:genrec/433/ |

Baselines: wedge +46 vs #501 2,451; m4 +66 vs #495 2,306; m3 +112.67 vs #653 2,301.33; recip +54.67 vs #719 2,234.33; ffl +13.00 vs #700 2,279.00.

## 4. Decision

**No K_geo v25 candidate is created.** The alignment mechanism is not under-powered; the codebook path is structurally closed by the frozen STE; the L1 prefix already carries most of the target information; and the graph/reconstruction gradients conflict. The only model-free alignment extension (prefix supervision) cannot provide the encoder-level signal the diagnosis would need, and reweighting the existing term would be hyperparameter tuning (forbidden by §19g). The five-motif v23 summary is delivered as the series close-out.

