# MotifGraphSID v79 Diagnostic: Historical Radial-Dispersion and Export-Integrity Meta-Audit

Status: **diagnostic-only; no formal Stage2/Stage3 training.**
Round: 81/100. Output JSON:
`results/research/motifgraphsid/V79_HISTORICAL_RADIAL_EXPORT_META_AUDIT.json`
(sha256 `59623aff4cd7b1226dda43b2c24aaf022928080e61ba7e919d4b63a5aa26cc2f`).
Script: `results/research/motifgraphsid/audit_v79_historical_radial_export_meta.py`.

## 1. Scope and inputs

- Discovered **59** saved MotifGraphSID result arms from
  `results/research/motifgraphsid/STAGE3_RESULT_v*hyperbolic.json` plus
  `STAGE3_RESULT_v3.json`.
- All 59 had saved `rqvae_best.pth`, `motifgraphsid_head.pth`, `item_sids.json`
  and `export_manifest.json`; **59/59 compatible** with the common
  MotifGraphSID RQVAE/readout state-dict layout, `skipped=[]`.
- Reconstructed catalog readout predictions `head(q)` on
  `stage1_GeneEmbedding/output_2018/sentence_t5.npy` (9,922×768) using catalog
  embeddings only (deterministic 512-item sample / 130,816 pairs for pairwise
  order statistics). **No `train/valid/test.parquet` labels were read; no
  test-set tuning or training occurred.**
- Joined each arm's Stage3 R@10/R@5/NDCG@10/full-hit count and Stage2
  provenance (SID collisions/groups, target sha) with readout norm/rank
  diagnostics and export-manifest flags.

## 2. Required Stage4 MCP call

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v75_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

Exit `0`; bundle unchanged:
`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
sha256 `7fdeff9b98df2ea47ef9f598fa02d651c7f4a960c79e2dd905aed3df33a27a55`.

| Metric (v75 vs v3) | Value |
|---|---|
| validation paired top-10 | 1485 vs 806, **+2.745pp**, `p=2.019e-121`, CI `[2.5026, 2.9636]pp`, discordant `806/127` |
| top-5 / top-1 | 1337 vs 612 (+2.931pp, p=9.354e-164); 513 vs 270 (+0.982pp, p=5.146e-27) |
| SID layers | L1 146 vs 46 (collision `.985285 vs .995364`); L2 6729 vs 4276 (`.321810 vs .569039`); L3 9587 vs 9482 (`.033763 vs .044346`) |
| migration | L1 `.015723`; L2 `0`; L3 `0`; full `0` |
| target geometry | overlap@10 `.4694`; effrank `24.600 vs 25.313`; mean pair cos `.036604 vs .114722`; mask agreement `1.0` |

## 3. Export-integrity meta-audit across all 59 arms

- `export_anomaly_arms = ["TIGER_2018_motifgraphsid_v75_hyperbolic_rq"]` only:
  - v75 manifest: `rewritten_from_checkpoint=true`,
    `original_differing_items=182`, and framework vs trainer-backup
    `changed_items=182`; token match framework=false, backup match=true
    (known Euclidean default rewrite).
- All other 58 arms:
  - manifest `rewritten_from_checkpoint=false`,
    `original_differing_items=0`, `differing_items=0`;
  - no trainer backup file (not rewritten).
- Candidate `distances/__init__.py` default lines:
  - **all 59 arms have `DEFAULT = "euclidean"`** (including v75; only v75's
    trainer selects `hyperbolic_lorentz`, making it the sole non-default metric
    arm and the sole export rewrite case).
- Token reconstruction vs framework SID:
  - 50/59 exact match (0 items);
  - 8 old arms show only 1–2 near-tie numerical differences
    (`v11`:1, `v12`:2, `v16`:1, `v17`:1, `v24`:1, `v32`:1, `v45`:1, `v48`:1
    items; CPU vs original export rounding);
  - v75 shows 182 differences (the export rewrite).
  No additional non-default-metric/export-anomaly arm was found.

## 4. Readout radial dispersion vs Stage3 outcome

Readout predictions `head(q)` have variable norms across all 59 arms (median
CV ~0.2–0.4; high-radius arms can reach CV up to .85 and max/min up to 58×).
Spearman correlations across arms:

| Relationship | All 59 compatible | Excluding export-anomaly v75 (58) |
|---|---:|---:|
| readout norm CV (`std/mean`) vs Stage3 R@10 | **rho = -0.4086**, `p=0.00131` | **rho = -0.4102**, `p=0.00138` |
| readout norm std vs R@10 | **rho = -0.4720**, `p=0.000161` | **rho = -0.4710**, `p=0.000190` |
| readout norm max/min vs R@10 | **rho = -0.6168**, `p=1.97e-7` | **rho = -0.6267**, `p=1.42e-7` |
| raw Euclid-vs-hyperbolic top-1 change vs R@10 | **rho = -0.4638**, `p=0.000216` | **rho = -0.4675**, `p=0.000215` |
| raw top-10 neighbor overlap vs R@10 | **rho = +0.5205**, `p=2.38e-5` | **rho = +0.5207**, `p=2.78e-5` |
| readout norm CV vs full-hit rate (`full/n_eval`) | **rho = -0.4086**, `p=0.00131` | **rho = -0.4102**, `p=0.00138` |

Top 10 arms by Stage3 R@10:

| Arm | R@10 | R@5 | NDCG@10 | Full hits | Norm mean/std CV | Norm min/max | Raw rho | Raw top10 overlap | Raw top1 change | Rewritten |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|
| v41 | .106168 | .084733 | .077928 | 2630 | .619 / .164 (.265) | .269 / 1.079 | .999174 | .9697 | .0488 | false |
| v54 | .105482 | .084127 | .077184 | 2613 | .496 / .162 (.327) | .244 / 1.003 | .999844 | .9904 | .0176 | false |
| v38 | .104796 | .084248 | .078136 | 2596 | .601 / .150 (.250) | .246 / 1.125 | .999262 | .9684 | .0352 | false |
| v40 | .104190 | .084208 | .076839 | 2581 | .600 / .150 (.250) | .253 / 1.061 | .999247 | .9680 | .0273 | false |
| v3 (baseline) | .104109 | .083643 | .075952 | 2579 | .611 / .116 (.190) | .340 / 1.006 | .999594 | .9740 | .0371 | false |
| v60 | .103827 | .084450 | .076420 | 2572 | .491 / .153 (.312) | .232 / .969 | .999858 | .9898 | .0195 | false |
| v29 | .103544 | .083118 | .076476 | 2565 | .709 / .139 (.197) | .307 / 1.125 | .999171 | .9754 | .0410 | false |
| v30 | .103020 | .081826 | .075077 | 2552 | .643 / .128 (.199) | .300 / 1.051 | .999404 | .9732 | .0254 | false |
| v44 | .103020 | .083078 | .076176 | 2552 | .644 / .152 (.236) | .272 / 1.119 | .999217 | .9699 | .0313 | false |
| v55 | .102777 | .082230 | .076332 | 2546 | .906 / .271 (.299) | .282 / 2.251 | .997085 | .9320 | .0840 | false |

Highest radial-dispersion arms are much worse than v41:

| Arm | R@10 | Norm CV | Norm max/min | Raw top10 overlap | Raw top1 change |
|---|---:|---:|---:|---:|---:|
| v8 | .091272 | .8504 | 31.05 | .7645 | .3164 |
| v22 | .093129 | .7153 | 58.30 | .6979 | .3496 |
| v13 | .096238 | .6597 | 14.16 | .9213 | .0723 |
| v11 | .095511 | .6541 | 18.05 | .5865 | .4961 |
| v12 | .098619 | .6517 | 13.90 | .9287 | .0625 |
| v10 | .091394 | .6237 | 31.83 | .5695 | .4590 |
| v15 | .097005 | .6089 | 28.94 | .3865 | .6973 |
| v14 | .095551 | .5992 | 25.85 | .9596 | .0566 |

Additional observations:

- All 59 arms normalized readout directions are effectively exactly
  hyperbolic-Euclidean order-equivalent: min normalized Spearman `0.9999999999995`,
  min normalized top-10 overlap `.9998`, normalized top-1 change `0.0` for all
  arms.
- Raw readout predictions across arms span Spearman `.7689–.99994`, top-10
  overlap `.3266–.9910`, and top-1 change `.0156–.7813`: widening radial
  dispersion does make hyperbolic ordering differ more from Euclidean ordering,
  but **the Stage3 outcome is significantly worse**; there is no historical arm
  with large radial spread and positive Stage3 delta over v41/v3 baseline.
- Only 4 arms exceed the v3 R@10 baseline (`v41`, `v54`, `v38`, `v40`), and all
  four sit at moderate radial CV (.25–.33) / max-min ratio (4.0–4.6×), not in
  the high-radial-spread tail.

## 5. Branch-closure conclusion

- Historical evidence across all 59 saved arms closes the current
  hyperbolic-radiality/target/readout/quantization-metric branch:
  - unit-radius targets give exact hyperbolic-Euclidean order equivalence;
  - normalized readout directions give exact equivalence across all 59 arms;
  - larger readout radial dispersion produces larger raw ordering divergence
    but correlates negatively with Stage3 R@10/full-hit performance
    (rho `-0.41` to `-0.62`, `p <= .0013`), with no positive outlier;
  - export-integrity audit detects only v75's known non-default-metric rewrite;
    all other arms are clean.
- v41 remains best (`R@10=.106168`, `R@5=.084733`, `NDCG@10=.077928`, full hits
  `2630`); v3 baseline `.1041095/.0836428/.0759519`; base_rq `.094663`;
  beh_rq `.103585`; v38 best NDCG `.078136`; v54 best clean hyperbolic readout
  `.105482`.
- No formal candidate is proposed from this closed branch. Next round
  (v80, diagnostic-only): comprehensive evidence/provenance integrity audit
  across all result JSONs and Stage2 metric records (catalogue-only recompute
  of SID L1/L2/L3 distinct/collision/entropy/conditional-G3 from saved
  `item_sids.json`, compare to recorded stage2 metrics, check result/Stage4
  hashes and best-arm table), with no labels/test.parquet, no training, and
  required Stage4 MCP call; keep `status="continue"`.
