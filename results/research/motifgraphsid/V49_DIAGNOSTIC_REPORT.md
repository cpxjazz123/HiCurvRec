# MotifGraphSID v49 Diagnostic Report — SID Prefix Hierarchy vs Independent Validation Reference

## Scope and leakage boundary

- **No formal Stage2/Stage3 training** this round; diagnostic-only.
- Reference built only from `results/stage0_build_parquet_2018/valid.parquet`
  (`sha256=c6d90d58435f0eac148ce88588de80557becaa8c6413859a67eed0a7c7d7180d`).
  `test.parquet` is never read; training-fusion events are not used to build or evaluate the reference.
- Validation rows: 24,772; directed next-item transitions (consecutive history plus `history[-1] -> target`):
  156,609; unique anchors 9,913; unique next items 9,916; reference-supported items 9,913.
- Reference profile: sublinear IDF-weighted next-item transition counts, rows L2-normalized, cosine
  top-k neighbors excluding self, scales k = 5/10/20/50/100.
- Common evaluation item set: intersection of six candidate target-valid masks and reference support =
  **9,885 items**. All SID prefixes and reference edges are evaluated on this identical item set.
- Candidates: v3, v38, v41, v44, v47, v48.
- Machine-readable output: `V49_DIAGNOSTIC_SID_REFERENCE_HIERARCHY.json`
  (deterministic; repeated-run SHA256 checked).
- Script self-tests cover contingency NMI/ARI identity/permutation/independence, pair fraction,
  reference edge capture and nested lift formulas, exact reference-cosine mode geometry and mutual
  component partition construction.

## Primary results (SID prefix hierarchy vs reference)

| candidate | L1/L2/L3 groups | L1/L2/L3 pair_fraction | L1/L2/L3 edge_capture@10 | L1/L2/L3 enrichment@10 | nested lift L1→L2 / L2→L3 @10 | mode gap L1 / L2 / L3 | Stage2 L3 coll. | Stage3 R@10 | Stage3 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | 46 / 4265 / 9446 | .035338 / .000506 / .000016 | .1607 / .0065 / .0004 | 4.549 / 12.939 / 23.473 | 2.845 / 1.814 | .00549 / .00668 / .00542 | .044346 | .104109 | .075952 |
| v38 | 141 / 6660 / 9610 | .011638 / .000178 / .000009 | .0876 / .0037 / .0002 | 7.523 / 20.526 / 21.281 | 2.728 / 1.037 | .00788 / .01022 / .00209 | .027918 | .104796 | .078136 |
| v41 | 138 / 6545 / 9553 | .012549 / .000263 / .000015 | .0897 / .0043 / .0003 | 7.149 / 16.466 / 18.280 | 2.303 / 1.110 | .00775 / .00784 / .00461 | .033461 | .106168 | .077928 |
| v44 | 93 / 5709 / 9515 | .017450 / .000301 / .000012 | .1092 / .0046 / .0002 | 6.257 / 15.270 / 13.048 | 2.440 / .855 | .00697 / .00721 / .00443 | .037392 | .103020 | .076176 |
| v47 | 148 / 6689 / 9557 | .011641 / .000221 / .000013 | .0879 / .0038 / .0003 | 7.554 / 17.198 / 23.318 | 2.276 / 1.356 | .00789 / .00813 / .00734 | .033159 | .100840 | .074325 |
| v48 | 125 / 6284 / 9514 | .012998 / .000285 / .000015 | .0918 / .0044 / .0004 | 7.066 / 15.507 / 27.570 | 2.195 / 1.778 | .00758 / .00672 / .00733 | .037492 | .102051 | .075409 |

Definitions:
- `edge_capture@k` = P(two items share SID prefix level l | they form a directed reference top-k edge).
- `pair_fraction` = P(two random distinct items share SID prefix level l).
- `enrichment@k` = edge_capture / pair_fraction (>1 means SID prefix co-membership carries reference
  neighbor information).
- `nested lift` = (edge_capture_fine/edge_capture_coarse) / (pair_fraction_fine/pair_fraction_coarse);
  >1 means reference edges are preferentially retained during hierarchical refinement.
- `mode gap` = exact reference-cosine difference between same-prefix pairs and comparison pairs:
  L1 vs across-L1, L2 vs same-L1-different-L2 siblings, L3 vs same-L2-different-L3 siblings.

## Findings

1. **All candidates show genuine multi-scale reference structure, but v41 is not the maximum.**
   Enrichment increases from L1 to L2/L3 for every candidate, and nested lifts exceed 1 for L1→L2
   in all candidates (2.20–2.85 @k=10) and for L2→L3 in most (0.86–1.81). However v47 has higher
   L1/L2 enrichment@10 than v41 (7.554/17.198 vs 7.149/16.466), and v48 has the highest L3 enrichment
   (27.570 vs 18.280) and higher L2→L3 lift (1.778 vs 1.110), yet v41 has the best Stage3 R@10
   (0.106168) and v47/v48 are the two weakest recent candidates.
2. **v3 is coarse at L1 (46 groups); fine-L1 hierarchy is more reference-enriched.**
   v3 has the highest absolute L1 edge capture (.1607) simply because L1 buckets are much larger
   (pair_fraction .0353), but its L1 enrichment is the lowest (4.549 @k=10, 3.517 @k=100). This
   confirms that raw capture must be interpreted together with cluster granularity/pair fraction.
3. **v41 and v38 have balanced nested hierarchy; v38 is more L2-dominant.**
   v38 (best NDCG@10 0.078136) has the strongest L2 reference separation (.01022) and very low L3
   sibling separation (.00209), with the highest L1→L2 nested lift@100 (2.2746) and L2 enrichment@100
   (11.680 vs v41 10.272). v41 has L1/L2/L3 mode gaps .00775/.00784/.00461 and high L3 enrichment@100
   (13.318), giving the best R@10. v47/v48 push L3 sibling separation to .00734/.00733 while dropping
   Stage3 R@10 below v3; over-separating L3 relative to L2 is **negatively** associated with Stage3
   NDCG in this six-candidate observational sample.
4. **NMI/ARI vs reference mutual-component partitions are not primary discriminators.**
   Reciprocal top-k reference graph components collapse to a giant component at k>=20
   (largest component fraction 0.9936 @k=20, 0.9999 @k=50/100; 0.9360 @k=10). Consequently ARI@k is
   essentially 0 for all SID levels (|ARI| <= 2.6e-4); NMI@10 is 0.14–0.17 and almost identical
   across candidates. The continuous edge-capture/enrichment and exact cosine mode-separation metrics
   carry the usable signal.
5. **Exploratory Stage2/Stage3 coupling (n=6, observational only).**
   - For Stage3 R@10: Spearman rho = +0.657 with L1→L2 nested lift@100, +0.543 with L1→L2 lift@10,
     -0.714 with L3 sibling mode gap, +0.714 with L3 ARI@10 (ARI is numerically degenerate, ignore),
     -0.371 with L2→L3 lift@10.
   - For Stage3 NDCG@10: rho = **-0.943** with L3 sibling mode gap, +0.829 with L1→L2 nested lift@100,
     -0.600 with L3 enrichment@10 and L2→L3 lift@10, +0.371 with L2 sibling mode gap.
   - Thus stronger coarse/mid-level nesting and restraint at the finest L3 split are the only
     consistent favorable signals; maximizing per-level reference enrichment alone is harmful.

## Implication for next hyperbolic mechanism

- Continuing to add radial depth to the target-builder prototype branch (v30/v32/v47/v48-style) is
  unsupported and has repeatedly lowered Stage3.
- The reference-hierarchy diagnostic points to the **RQ-VAE cumulative readout** as the next untested
  coupling point: target geometry fixes coarse/L2 nesting, while the current Huber coordinate loss
  treats radial and angular readout errors with uniform Euclidean quadratic/linear weights. A c=1
  Lorentz tangent-chart readout objective changes that balance via `sinh` radial/angular coupling
  without changing the proven v41 target or adding tunable parameters.
- v50 spec below therefore keeps the exact frozen v41 target byte-identical and tests only a
  hyperbolic structure-distillation objective on the RQ-VAE readout.

## Reproduction

```bash
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
  results/research/motifgraphsid/diagnose_v49_sid_reference_hierarchy.py
```

Outputs:
- `results/research/motifgraphsid/V49_DIAGNOSTIC_SID_REFERENCE_HIERARCHY.json`
- `results/research/motifgraphsid/V49_DIAGNOSTIC_REPORT.md`
- `results/research/motifgraphsid/HYPERBOLIC_MECHANISM_v50.md`
