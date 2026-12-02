# Issue #479 contract — graphhub L2 parent-group normalized cut

## Candidate and baseline

| item | value |
|---|---|
| candidate | `stage2_RQ-VAE/TIGER_2018_graphhub_rq` |
| baseline | `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` |
| baseline commit | `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a` |
| graph | `assets/behavior_graph_2018/undirected.npz` |
| graph sha256 | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |
| item ids sha256 | `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d` |
| train sha256 | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |
| frozen rows | train targets `9892`, catalogue `9922` |

`results/research/issue479/PROVENANCE.json` records every baseline and candidate file hash,
the changed files (`train_rqvae.py`, `model/layers.py`, `model/model.py`), and the added files
(`graphhub.py`, three scripts, one test file). The model changes only add
`init_codebook_from_centers` and optional explicit first/second centers; the default
`init_codebook` path is unchanged.

## Mechanism

For each global L2 code `k`:

1. Members `M_k` are the training rows with L1 label `k` (the baseline L1 KMeans labels).
2. Members are grouped by their training-side L1 parent label. Codes with `|groups| < 2` are
   not eligible.
3. `A_pq` counts frozen training-graph edges between parent groups `p` and `q`;
   `vol_p = sum_q A_pq`.
4. A deterministic normalized-cut bipartition is computed on the parent aggregate graph.
   The two sides' residual means become the replaced L2 centers.
5. `eligible(k)` is `|M_k| >= 30`, `hetero(k) >= median(hetero)`, and `|groups| >= 2`.
   `hetero` and the threshold are the #478 definitions.
6. If the aggregate graph has no inter-parent edge, the #478
   `structureless_kmeans` fallback is used and labeled as such.
7. The center count stays 256. Missing centers are supplied by merging un-split code pairs
   ordered by graph cross-edge density, not by encoder distance.

L1 initialization and argmin, L3 initialization, Sinkhorn/argmax, graph-coordinate ramp,
loss, gradient path, export and SID length remain the baseline paths. The target is
training-only and is not read by the exporter.

## Expected zero-structure behavior

When no code is eligible, `split_details` is empty and
`build_second_level_centers` returns the baseline KMeans centers unchanged. The test
`test_zero_path_matches_baseline_kmeans` checks this path, and
`test_equivalent_centers_reproduce_all_levels_and_loss` checks the three-level equivalence
when the explicit centers equal the baseline centers.

## Code acceptance (actual, no training)

| check | value |
|---|---|
| `tests/test_graphhub.py` | 36 passed |
| parent-group split unit test | two parent groups, one cross edge; sides equal parents |
| no-cross-edge unit test | `structureless_kmeans` fallback |
| coverage identity | `fiedler 16 + structureless 9 + skipped 0 = eligible 25` in the CPU init receipt; training receipt is `24 + 4 + 0 = 28` |
| `actual_centers` | 256 |
| `duplicate_pairs` | 0 |
| CPU init `centers_sha256` | `68b927b4463eaa884e61a61ca99f7a99b5938b1d0273b8526f33515aeb9b4f98` |
| GPU training `centers_sha256` | `4dad6831e8cd775d41854b0755f1335e612690c585d54108c08e43b298a60394` |
| loss/gradient receipt | `loss_invariance.json`, finite gradients, no zero-only path |
| DDP smoke | `world=4`, `DDP_OK` |
| real entry admission | `checks.run_all` passed: entry PASS, behavior_graph NOT_APPLICABLE |

The CPU init receipt and the GPU training receipt differ because the encoder forward runs
on different devices; each receipt is internally consistent and is retained separately.
The GPU receipt `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/graphhub_init.json` is the
one used by the formal run.

## Stage2 and SID acceptance

Formal run: `world_size=4`, `1024` per rank, no gradient accumulation, global batch
`4096`, `1000` epochs, seed `42`, four L40S cards, port from the launcher.

| item | value |
|---|---|
| final SID table | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/item_sids.json` |
| final SID sha256 | `82a92031fc8c181fe65f3da1fd897ed1e500982903c20510900f2b836051510d` |
| checkpoint sha256 | `2332732cfd0e470ec78d31e5adcd7ee6dca25201289ee3f3ac99af41e52c7e9b` |
| export check | 84 in-memory items differed; table rewritten from checkpoint; final `tokens_match=true` |
| L3 collision | `0.035375932271719424` |
| occupancy (L1/L2/L3) | `251 / 256 / 256` |
| L1 Hard ER | `16.661552915845824` |
| L1 positive hit rate (P) | `0.10556273211690619` |
| L1 negative hit probability (N) | `0.006335707880896964` |
| SID quality gate | `allow=true`; collision below 0.40; quant-error `0.105` and effective rank `9.08` only warning |
| layer record | `stage2_metrics/82a92031...json` |
| graph target | `results/research/issue378/graph_coords.npz` |
| graph target sha256 | `a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef` |
| graph target content digest | `3b77e7b0f69713ef3e20e1c765e85bd29029f043b8b3ed70aa447e03afae219c` |
| graph target rule | `curvature_gain.graph_diffusion.v1` |

The P/N/C values use the frozen #252 layer-metrics definitions on the 2018 validation
split before any Stage3 score is read. The target identity is declared in
`stage2_RQ-VAE/TIGER_2018_graphhub_rq/graphcoord.py` and repeated in the stage2 metrics
record so the Stage4 `stage2_target_identity` check can compare the two.

## Stage3/Stage4

The Stage3 run is `results/stage3_T5Train/TIGER_2018_graphhub_rq/logs/Amazon_2018_Instruments/Dec-02-2026_16-44-55`
(150/150 epochs, world 4, seed 42, beam 20). It reached `test_R@10=0.10132407556919103`,
below the issue threshold `0.1035846923946391` and below R2 163 `0.10293880187308252`.
Stage4 returned `PASS` and `archive_ready=true`; the audit report and paired decomposition
are in `stage4_audit.json` and `stage3_analysis.json`. This is a completed negative
experiment, not a protocol failure and not a reason to retune or rerun.
