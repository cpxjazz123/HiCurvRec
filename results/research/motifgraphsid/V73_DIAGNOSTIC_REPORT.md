# MotifGraphSID v73 Diagnostic: Stage3 Sensitivity and SID Partition Audit

Status: **diagnostic-only, no formal Stage2/Stage3 training in this round.**
Round: 75/100. Base for all deltas: `TIGER_2018_motifgraphsid_v41_hyperbolic_rq`
(Stage3 R@10 `0.106168`, R@5 `0.084733`, NDCG@10 `0.077928`).

## Reproduction and scope

- Script: `results/research/motifgraphsid/diagnose_v73_sid_stage3_sensitivity.py`
- Output JSON: `results/research/motifgraphsid/V73_DIAGNOSTIC_SID_SENSITIVITY.json`
  - JSON sha256: `43bbddb3e09db091d4c84a8afc35d27cbe457525272ea348da64ae0875f29670`
- Inputs: six saved formal result JSONs (`v38`, `v41`, `v54`, `v68`, `v70`, `v72`),
  their saved `item_sids.json`, frozen target `.npz` files, Stage2
  `training_metrics.jsonl`, and stage4 collect bundles.
- No `test.parquet` is read. Reference hierarchy uses only the saved v41 SID
  export and frozen targets; no training fusion events or validation/test labels
  are used to fit anything.
- 9,885/9,922 target-valid items are common across all six candidates; all
  SID/target partition comparisons below are on those 9,885 valid items
  (Stage2 metric records are over all 9,922 items and are cited separately).

## Stage4 MCP diagnostics (required this round)

Command executed:

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v72_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

Result: exit `0`, refreshed bundle at
`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v72_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/3941cd1cc906_5ac79efa7647/collect.json`,
bundle sha256 `888e63975d65bf7bed3333b493ffa3394675306da394e9d42f095b416b3f05cf`.
The round-74 committed v72 result JSON recorded bundle sha
`6f0bcfd3c65d1cd3036f08cb1b9ca432edf68f5e2c8140732f710dd97dbf80c9` for the
same path; the refreshed bundle was recomputed by the same stage4 call with
identical validation/SID/target values below.

| Comparison | Validation paired top-10 | SID layers (cand vs base) | Migration same-fraction | Target geometry |
|---|---|---|---|---|
| v72 vs v3 (sha `888e6397...`) | 1481 vs 806, delta **+2.729pp**, McNemar `p=1.848e-122`, CI `[2.4905, 2.9555]pp`, discordant `796/121`, `n=24734` | L1 129 vs 46 (collision .9870 vs .9954, max 340 vs 626); L2 6417 vs 4276 (.3533 vs .5690); L3 9581 vs 9482 (.0344 vs .0443) | L1 .000806; L2 0; L3 0; full 0 | effrank 25.172 vs 25.314; mean pair cos .03556 vs .11472; neighbor overlap@10 .4972; valid-mask agreement 1.0 |
| v72 vs v41 (sha `4c894fa6...`) | 1481 vs 1485, delta **-0.016pp**, `p=0.7376`, CI `[-0.0889, 0.0647]pp`, discordant `38/42` | L1 129 vs 138 (.9870 vs .9861); L2 6417 vs 6569 (.3533 vs .3379); L3 9581 vs 9590 (.0344 vs .0335) | L1 .064906; L2 .000806; L3 0; full 0 | effrank 25.172 vs 24.600; mean pair cos .03556 vs .03660; overlap@10 .8558; mask 1.0 |
| v72 vs v54 (sha `4711ca24...`) | 1481 vs 1485, delta **-0.016pp**, `p=0.7376`, CI `[-0.0889, 0.0647]pp`, discordant `38/42` | L1 129 vs 55; L2 6417 vs 3536; L3 9581 vs 9263 | L1 .070046; L2 .000806; L3 0; full 0 | effrank 25.172 vs 24.600; overlap@10 .8558; mask 1.0 |

These stage4 results reproduce the round-74 direction: v72 beats v3 on the
paired validation diagnostic but is slightly below v41/v54 and far below v41
on formal Stage3 (R@10 `.101001` vs `.106168`).

## Stage3 layer-hit decomposition and hierarchy tradeoff

For every arm, `full//n_eval == test_R@10` and the full-hit probability factors
exactly as `L1_rate * P(L2|L1) * P(L3|L2) * P(full|L3)` (all arms share
`n_eval=24772`). `log_factor_contributions` below are
`log(factor_arm / factor_v41)`; their sum equals `log(full_hits/full_hits_v41)`.

| Arm | R@10 | ΔR@10 pp | R@5 | NDCG@10 | L1 hits | L2 hits | L3 hits | Full | P(L2\|L1) | P(L3\|L2) | P(full\|L3) | log contributions: L1 / L2\|L1 / L3\|L2 / full\|L3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| v41 | .106168 | 0.000 | .084733 | .077928 | 16048 | 4351 | 3350 | **2630** | .271124 | .769938 | .785075 | reference |
| v38 | .104796 | -0.137 | .084248 | **.078136** | 15482 | 4252 | 3299 | 2596 | .274642 | .775870 | .786905 | -0.0359 / +0.0129 / +0.0077 / +0.0023 |
| v54 | .105482 | -0.069 | .084127 | .077184 | 22887 | 5935 | 3406 | 2613 | .259318 | .573884 | .767176 | +0.3550 / -0.0445 / -0.2939 / -0.0231 |
| v68 | .101041 | -0.513 | .081301 | .074934 | 23639 | 7940 | 3456 | 2503 | .335886 | .435264 | .724248 | +0.3873 / +0.2142 / -0.5704 / -0.0806 |
| v70 | .102656 | -0.351 | .082553 | .076224 | 15210 | 4261 | 3225 | 2543 | .280145 | .756865 | .788527 | -0.0536 / +0.0327 / -0.0171 / +0.0044 |
| v72 | .101001 | -0.517 | .081180 | .074415 | 15915 | 4147 | 3209 | 2502 | .260572 | .773812 | .779682 | -0.0083 / -0.0397 / +0.0050 / -0.0069 |

Absolute layer-hit deltas vs v41:

| Arm | ΔL1 | ΔL2 | ΔL3 | Δfull | L1 first-loss fraction |
|---|---:|---:|---:|---:|---:|
| v38 | -566 | -99 | -51 | -34 | .3750 vs .3522 |
| v54 | +6839 | +1584 | +56 | -17 | .0761 vs .3522 |
| v68 | +7591 | +3589 | +106 | -127 | .0457 vs .3522 |
| v70 | -838 | -90 | -125 | -87 | .3860 vs .3522 |
| v72 | -133 | -204 | -141 | -128 | .3575 vs .3522 |

Key decomposition facts:

- v41 maximizes full hits (2630) by balancing **moderate L1 coverage** (16048)
  with near-best conditional purity (`.2711 / .7699 / .7851`), not by maximizing
  any single layer.
- v54 and v68 expand coarse L1 recall massively (`+6839/+7591` L1 hits; Stage2
  L1 groups only 55/91, max buckets 834/1365), but lose `19.61/33.47pp` in
  `P(L3|L2)` and `1.79/6.08pp` in `P(full|L3)`; the L1 gain almost exactly
  cancels for v54 (full -17) and dominates for v68 (full -127).
- v38 improves conditional purity slightly (`+.35/+.59/+.18pp`) and has the
  best NDCG@10, but loses 566 L1 hits, giving full -34 and R@10 -.137pp.
- v72 is nearly v41 on target cosine (`.990228`) and top-10 overlap
  (`.8552`), and its `P(L3|L2)` is even +0.39pp higher, yet it loses 133 L1
  hits and 204 L2 hits; its `log_ratio` loss is dominated by `P(L2|L1)`
  (`-0.0397`) and `L1_rate` (`-0.0083`), giving full -128 and R@10 -.517pp.
- v70 loses mainly L1 coverage (`-0.0536` log) despite slightly better
  `P(L2|L1)` (`+0.0327`), and its target perturbation is smaller than v38's
  cosine gap yet its Stage3 loss is larger than v38's; target closeness is not
  monotonic in Stage3 outcome.

## Target geometry and nearest-neighbor rank shifts vs v41

Target comparison over the 9,885 common valid items (unit cosine; reference
top-10 neighbor set from v41):

| Arm | Target sha prefix | Target cos mean (std) | Top-10 neighbor overlap | Rank of v41 top-1 neighbor in arm (mean) | Rank of v41 top-10 neighbors in arm (mean) | Target geometry effrank / mean pair cos |
|---|---|---|---:|---:|---:|---|
| v38 | 65e60300480b | .961226 (.030216) | .7414 | 2.21 | 9.42 | 25.917 / .03655 |
| v54 | 4e829b73bb92 | 1.000000 (6e-8) | 1.0000 | 1.00 | 5.50 | 24.600 / .03670 |
| v68 | 4e829b73bb92 | 1.000000 (6e-8) | 1.0000 | 1.00 | 5.50 | 24.600 / .03670 |
| v70 | ccc3091f8618 | .979497 (.025183) | .8491 | 1.39 | 6.61 | 24.988 / .03614 |
| v72 | 3941cd1cc906 | .990228 (.007812) | .8552 | 1.37 | 6.52 | 25.172 / .03566 |
| v41 | 4e829b73bb92 | 1.000000 (0) | 1.0000 | 1.00 | 5.50 | 24.600 / .03670 |

v72's target is by construction the geodesic midpoint of v38/v41; its target
geometry is nearly v41's (mean cosine `.9902`, top-10 overlap `.8552`), yet its
learned SID partition is not nearly v41's (below). v54 and v68 use
**byte-identical v41 target files** (same sha256) and still produce different
SID partitions and Stage3 results because their Stage2 readout objectives and
optimization paths differ.

## SID partition audit vs v41 on 9,885 valid items

Prefix labels are factorized over unique token prefixes per arm; NMI uses sqrt
normalization and ARI is the standard adjusted Rand index. `same` is the
fraction of items with identical raw token prefix strings.

| Arm | L1 NMI | L1 ARI | L1 same | L1 groups / H(bits) | L2 NMI | L2 ARI | L2 same | L2 groups | L3 NMI | L3 ARI | L3 same | L3 groups | full-4 same |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v41 | 1.0000 | 1.0000 | 1.0000 | 138 / 6.626 | 1.0000 | 1.0000 | 1.0000 | 6545 | 1.0000 | 1.0000 | 1.0000 | 9553 | 1.0000 |
| v38 | .6650 | .3791 | .0308 | 141 / 6.698 | .9387 | .1257 | .0001 | 6660 | .9960 | .2383 | .0000 | 9610 | 0.0000 |
| v54 | .5780 | .2373 | .1569 | 55 / 4.892 | .8890 | .1386 | .0011 | 3528 | .9931 | .2158 | .0000 | 9230 | 0.0000 |
| v68 | .5741 | .1930 | .0169 | 91 / 4.346 | .8525 | .1015 | .0001 | 2410 | .9895 | .1966 | .0000 | 8845 | 0.0000 |
| v70 | .6854 | .4265 | .1082 | 142 / 6.668 | .9382 | .1634 | .0011 | 6558 | .9954 | .2251 | .0000 | 9550 | 0.0000 |
| v72 | .6843 | .4355 | .0649 | 129 / 6.544 | .9362 | .1613 | .0008 | 6395 | .9955 | .3039 | .0000 | 9544 | 0.0000 |

Conditional SID structure on the same valid items:

| Arm | H(L2\|L1) bits | H(L3\|L2) bits | L1 children mean/max | L2 children mean/max | L2 singleton-L3-child fraction |
|---|---:|---:|---|---|---:|
| v41 | 5.7035 | .8552 | 47.43 / 118 | 1.460 / 40 | .7367 |
| v38 | 5.7129 | .7960 | 47.23 / 121 | 1.443 / 34 | .7380 |
| v54 | 6.1493 | 2.0715 | 64.15 / 180 | 2.616 / 48 | .5145 |
| v68 | 5.6908 | 2.9733 | 26.48 / 174 | 3.670 / 63 | .5095 |
| v70 | 5.6692 | .8475 | 46.18 / 113 | 1.456 / 31 | .7383 |
| v72 | 5.7564 | .8845 | 49.57 / 122 | 1.492 / 30 | .7209 |

Observations:

- Even the closest target arm v72 has low L2/L3 partition alignment with v41
  (ARI `.1613/.3039`; only 6.49% items share L1 prefix, 0.08% share L2, 0% L3),
  despite NMI `.936/.996` being inflated by many singleton groups.
- v54 and v68 (identical v41 target bytes) also have low L1/L2 alignments
  (L1 ARI `.237/.193`; L2 ARI `.139/.102`) and dramatically different L1
  group counts (55/91 vs v41's 138), showing target bytes alone do not fix the
  hierarchical partition learned by RQ-VAE.
- v41's advantage is a **balanced hierarchical partition**: it is not the
  highest L1 entropy (v38 6.698 and v70 6.668 are higher), not the largest L1
  child count, and not the largest L2->L3 child entropy (v54 2.07, v68 2.97);
  it is the joint product of hit volume and conditional purity across L1/L2/L3.

## Stage2 trajectory evidence

Selected `training_metrics.jsonl` rows (all files under each run's
`logs/training_metrics.jsonl`; full details in V73 JSON):

| Arm | ep50 L1 unique / max | ep200 L1 unique / max | ep500 L1 unique / max | ep1000 raw_unique / collision | final structure_loss |
|---|---|---|---|---|---|
| v38 | 28 / 2375 | 41 / 1237 | 112 / 335 | 9645 / .027918 | .000444 |
| v41 | 25 / **2099** | 44 / 893 | 106 / 339 | 9590 / .033461 | .000422 |
| v54 | 26 / 2602 | 31 / 1848 | 48 / 879 | 9263 / .066418 | .057932 |
| v68 | 56 / 3303 | 99 / 1602 | 89 / 1409 | 8880 / .105019 | .074873 |
| v70 | 32 / 2157 | 47 / 857 | 103 / 434 | 9585 / .033965 | .000426 |
| v72 | 31 / 2478 | 45 / 1020 | 99 / 379 | 9581 / .034368 | .000433 |

- v41 has the smallest epoch-50 L1 max-bucket collapse (`2099`) among all six;
  v54/v68 have the largest (`2602/3303`) and remain coarsely collapsed
  (final L1 unique 55/91, Stage2 L3 collision `.0664/.1050`).
- v54/v68 are exactly the arms with nonzero residual/prototype readout losses
  (`structure_loss .0579/.0749`); the other arms use pure-Huber readout
  (`~.00042-.00044`). This links readout additions to both early L1 collapse and
  degraded `P(L3|L2)`/full hits.
- v72 and v70 preserve v41's low structure-loss magnitude and near-v41
  trajectory shape, yet a small target change still perturbs the eventual
  discrete L2/L3 partition enough to lose ~87-128 full hits.

## Conclusion for v74

1. **v41's advantage is balanced hierarchy, not target geometry closeness.**
   The full-hit/R@10 product is maximized by v41's moderate L1 coverage plus
   high conditional purity. Expanding coarse L1 recall (v54/v68) fails through
   `P(L3|L2)`/`P(full|L3)` collapse; shrinking L1 coverage (v38/v70/v72 and
   v72's L2) loses directly.
2. **Small target perturbations do not preserve v41 SID semantics.** v72's
   target is nearly v41's (cos `.9902`, overlap@10 `.8552`, rank shift small)
   but its L2/L3 token partitions are largely reshuffled (ARI `.161/.304`) and
   Stage3 R@10 drops `.517pp`. Target cosine/overlap is not monotone in Stage3
   quality across candidates.
3. **Even exact target bytes do not preserve SID semantics when readout
   optimization changes.** v54/v68 use byte-identical v41 targets and pure
   v41-plus-extra-loss objectives; their L1/L2 partitions differ strongly
   (ARI `.237/.139` and `.193/.102`) and their Stage3 results span R@10
   `.1055` to `.1010`.
4. **Therefore no non-trainable target transform can be claimed to preserve
   v41 SID semantics a priori.** The only exact identity is v41's own frozen
   target + pure-Huber objective, which is the existing mechanism and cannot be
   rerun as a duplicate. The minimal falsifiable next test is an **exact target
   isometry**: apply a fixed orthogonal transform to v41 target vectors that
   preserves norms, pairwise inner products, nearest-neighbor sets, and c=1
   hyperbolic distances exactly, while keeping v41's pure-Huber readout and
   adding no residual/prototype/target-consensus terms. That is the v74 spec:
   if even an exact target isometry reshuffles SID partitions and degrades
   Stage3, the non-trainable target-transform branch is closed and subsequent
   work must target explicit hierarchical assignment/balance rather than target
   interpolation or readout losses. Full spec:
   `results/research/motifgraphsid/HYPERBOLIC_MECHANISM_v74.md`.
