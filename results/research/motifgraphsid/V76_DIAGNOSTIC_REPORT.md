# MotifGraphSID v76 Diagnostic: Quantization Cost Geometry, Assignment Margins, and Export Integrity

Status: **diagnostic-only; no formal Stage2/Stage3 training in this round.**
Output JSON: `results/research/motifgraphsid/V76_ASSIGNMENT_METRIC_DIAGNOSTIC.json`
(sha256 `2aba33a1e2312d4ee18b22b426f299d09883a7802d2435a36c707fa8b25c1c30`).
Script: `results/research/motifgraphsid/diagnose_v76_assignment_geometry.py`.

## 1. Scope and leakage boundary

- Inputs read: catalog Stage1 embeddings
  `stage1_GeneEmbedding/output_2018/sentence_t5.npy` (9,922×768, sha256
  recorded in JSON), saved v41/v75 `rqvae_best.pth` state dicts, saved SID
  exports (`item_sids.json`, including v75 `item_sids.trainer.json` backup),
  `export_manifest.json`, and existing Stage3 result JSONs.
- **No** `train.parquet`/`valid.parquet`/`test.parquet` labels were read; no
  test/validation distribution was used for selection or tuning.
- Model architecture/config is identical to v41: encoder 768→512→256→128→32,
  three 256×32 codebooks, KMeans seed 42, `sk_epsilon=0.003`, `sk_iters=50`;
  v41 uses Euclidean cost, v75 uses c=1 Lorentz hyperbolic cost. Each model was
  traversed with its own selected metric and separately compared to both the
  framework-final SID and the trainer backup SID.

## 2. Stage4 MCP refresh (required this round)

Called:

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v75_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

Exit `0`; refreshed bundle:
`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
with sha256 `7fdeff9b98df2ea47ef9f598fa02d651c7f4a960c79e2dd905aed3df33a27a55`
(now embeds committed `STAGE3_RESULT_v75`; validation/SID/target values match
the round-77 committed bundle `c5cf5a9c...`).

| Stage4 metric (v75 vs v3) | Value |
|---|---|
| validation paired top-10 | 1485 vs 806, delta **+2.745pp**, `p=2.019e-121`, CI `[2.5026, 2.9636]pp`, discordant `806/127`, `n=24734` |
| top-5 | 1337 vs 612, **+2.931pp**, `p=9.354e-164`, CI `[2.6967, 3.1697]pp`, discordant `782/57` |
| top-1 | 513 vs 270, **+0.982pp**, `p=5.146e-27`, CI `[0.8086, 1.1564]pp`, discordant `384/141` |
| SID layers | L1 146 vs 46 (collision `.985285 vs .995364`); L2 6729 vs 4276 (`.321810 vs .569039`); L3 9587 vs 9482 (`.033763 vs .044346`) |
| migration | L1 `.015723`; L2 `0`; L3 `0`; full `0` |
| target geometry | overlap@10 `.4694`; effrank `24.600 vs 25.314`; mean pair cos `.036604 vs .114722`; mask agreement `1.0` |

The committed v75 vs v41 bundle (`4c124e8a...`) remains unchanged: validation
paired top10 1485 vs 1485, delta 0.0, p=1.0, CI [0,0]; target overlap@10 1.0;
SID migration L1 `.182624`/L2 `.004132`/L3 0.

## 3. Quantization cost order and assignment-margin geometry

For each checkpoint and each level L1/L2/L3, Euclidean and c=1 Lorentz
hyperbolic cost matrices were computed on the **same** latent residual rows and
codebook vectors along that model's own metric path. Spearman/Kendall are over
deterministic item subsets (2048 items for Spearman, 256 for Kendall; 256
codebook entries/item). Margin = top-2 cost minus top-1 cost under the model's
own metric.

| Model / level | Spearman rho | Kendall tau | Argmin changed items (%) | Own margin changed mean / median | Own margin unchanged mean / median | Changed in lowest own-margin quartile | Latent / codebook norm mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| v41 L1 | .999948 | .994006 | 49 / 9922 (.494%) | 2.685e-4 / 9.034e-5 | 9.282e-3 / 7.047e-3 | **100%** | .29284 / .17162 |
| v41 L2 | .999998 | .998978 | 85 / 9922 (.857%) | 1.953e-5 / 9.927e-6 | 2.068e-3 / 1.365e-3 | **100%** | .14226 / .10273 |
| v41 L3 | 1.000000 | .999622 | 18 / 9922 (.181%) | 3.581e-6 / 2.133e-6 | 1.067e-3 / 7.244e-4 | **100%** | .11456 / .06539 |
| v75 L1 | .999946 | .993821 | 47 / 9922 (.474%) | 4.754e-4 / 3.608e-4 | 3.073e-2 / 2.363e-2 | **100%** | .29202 / .17725 |
| v75 L2 | .999998 | .998972 | 118 / 9922 (1.189%) | 5.060e-5 / 2.673e-5 | 8.282e-3 / 6.112e-3 | **100%** | .14142 / .10233 |
| v75 L3 | 1.000000 | .999611 | 17 / 9922 (.171%) | 1.792e-5 / 1.045e-5 | 5.233e-3 / 3.951e-3 | **100%** | .11390 / .06444 |

Additional observations:

- Changed assignments are **4× enriched** in the lowest own-margin quartile
  (enrichment ratio `3.999` for every level); changed-item margins are ~10× to
  3 orders of magnitude smaller than unchanged-item margins.
- Rank of own top-1 in the other metric: mean `0.00504 / 0.00877 / 0.00181`
  (v41 L1/L2/L3) and `0.00484 / 0.01199 / 0.00171` (v75 L1/L2/L3); median and
  p90 are `0` in every case, i.e., top-1 is usually identical under both
  metrics, with rare near-tie flips.
- L3 Sinkhorn training audit (own metric vs other metric on L3 cost matrix):
  - v41: own Sinkhorn vs own argmin changed `1321` (13.31%); own Sinkhorn vs
    other Sinkhorn `351` (3.54%); own Sinkhorn vs other argmin `1330` (13.40%).
  - v75: own Sinkhorn vs own argmin changed `1356` (13.67%); own Sinkhorn vs
    other Sinkhorn `311` (3.13%); own Sinkhorn vs other argmin `1341` (13.52%).
- Conclusion from cost geometry: at the actual Stage2 latent/codebook scale
  (norms ~0.06–0.3), c=1 hyperbolic distance is **almost order-isomorphic to
  squared Euclidean**; it only flips near-tie boundary decisions, not the
  global neighborhood geometry. This explains why changing the metric mostly
  reshuffles discrete SID boundaries rather than providing a new hierarchical
  geometric signal.

## 4. Framework export rewrite discovered: v75 formal SID was re-exported with Euclidean metric

The diagnostic script verified exact token agreement:

- v41 computed Euclidean tokens match framework `item_sids.json` exactly
  (`[0,0,0]` per-level mismatches; `export_manifest.json` has
  `rewritten_from_checkpoint=false`, `original_differing_items=0`).
- v75 computed **hyperbolic** tokens match `item_sids.trainer.json` backup
  exactly (`[0,0,0]` mismatches; backup sha256
  `58a612c8bf77f3904c510b820c7de1f9a7760745391ab1a8879aed87c20936d8`), but
  **do not match framework-final `item_sids.json`**:
  - per-level token mismatches: L1 `47`, L2 `146`, L3 `144`;
  - rows with any first-3-level mismatch: **182 / 9922**;
  - `export_manifest.json`: `rewritten_from_checkpoint=true`,
    `original_differing_items=182`, `original_sid_sha256=58a612...`,
    final `sid_sha256=b9a04b54...`.
- Framework-vs-trainer SID partition comparison for v75:
  - L1: NMI `.994488`, ARI `.990939`, same-prefix `.995263`, changed items
    `47`; groups `146` vs `146`.
  - L2: NMI `.999012`, ARI `.992331`, same-prefix `.983370`, changed prefix
    rows `165`; groups `6729` vs `6718`.
  - L3: NMI `.999962`, ARI `.996841`, same-prefix `.981657`, changed prefix
    rows `182`; groups `9587` vs `9584`.
- Root cause (read-only source audit):
  - `tools/stage2_runtime/launcher._bind_checkpoint_provenance()` invokes
    `python -m tools.stage2_identity.export_check --rewrite` after training.
  - `export_check._build_model()` instantiates `package.RQVAE(config)` without
    passing the trainer-selected `DISTANCE`; `RQLayer` therefore falls back to
    `distances.build_distance()` → `distances.DEFAULT`.
  - Both v41 and v75 candidate `distances/__init__.py` keep
    `DEFAULT = "euclidean"`; v41 is unaffected because its selected metric is
    Euclidean, while v75's trainer selected `hyperbolic_lorentz` explicitly in
    `train_rqvae.py` but left `DEFAULT="euclidean"`. The export gate silently
    re-exported v75 with Euclidean assignments and overwrote 182 items of the
    trainer's hyperbolic SID.
- Implication: **v75 Stage3 (`R@10 .100840`) consumed the framework's Euclidean
  re-export, not the trainer's hyperbolic SID export.** Therefore v75 cannot be
  used as evidence on hyperbolic quantization SID quality; its result is
  invalidated by the export-rewrite mismatch (while its Stage2 training
  checkpoint was genuinely trained with the hyperbolic metric).

## 5. Cross-candidate SID partition and Stage3 decomposition vs v41

| Candidate | Stage3 R@10 | Full hits vs v41 | Layer deltas L1/L2/L3/full | SID ARI vs v41 L1/L2/L3 | Same-prefix L1/L2/L3 |
|---|---:|---:|---|---|---|
| v41 | .106168 | 0 (2630) | 0 / 0 / 0 / 0 | 1 / 1 / 1 | 1 / 1 / 1 |
| v72 | .101001 | -128 | -133 / -204 / -141 / -128 | .4349 / .1607 / .3039 | .0649 / .0008 / 0 |
| v74 | .099023 | -177 | -1728 / -314 / -151 / -177 | .3993 / .1473 / .1893 | .0069 / 0 / 0 |
| v75 (framework-rewritten SID) | .100840 | -132 | -1051 / -153 / -123 / -132 | .4923 / .2051 / .2663 | .1826 / .0041 / 0 |

Full-hit log-factor contributions vs v41:

| Candidate | L1-rate | P(L2\|L1) | P(L3\|L2) | P(full\|L3) | Total |
|---|---:|---:|---:|---:|---:|
| v72 | -.0083 | -.0397 | +.0050 | -.0069 | -.0499 |
| v74 | -.1139 | +.0390 | +.0288 | -.0235 | -.0697 |
| v75 | -.0677 | +.0319 | -.0016 | -.0141 | -.0515 |

v75's framework-rewritten full-hit loss is again dominated by L1 coverage
(`-.0677`); its higher `P(L2|L1)` (`+.0319`) cannot compensate.

## 6. Decision and next step

- The raw c=1 Lorentz quantization metric is nearly order-isomorphic to
  Euclidean on actual latent/codebook norms; its assignment effect is
  near-tie boundary noise. This branch is **not** a promising route to improve
  v41's balanced hierarchy.
- More importantly, the framework `export_check --rewrite` path ignores
  candidate-selected non-default metrics and overwrote v75's hyperbolic SID;
  v75's formal Stage3 score is invalid for judging that mechanism. No duplicate
  formal v75 rerun will be launched (CLAUDE §19g single-run rule).
- Next round (v77, diagnostic-only): verify in an isolated temporary copy that
  setting the candidate's `distances.DEFAULT` to the selected metric (or
  equivalently ensuring `export_check` builds the model with the candidate's
  injected metric) makes the export reproduction match v75's trainer hyperbolic
  SID exactly (0 differing items) without touching framework source or
  rerunning training; write the regression/spec requirements for any future
  non-Euclidean metric candidate. Do not launch a new mechanism until a
  structurally non-order-isomorphic hyperbolic hypothesis is specified without
  tunable scaling.
