# Issue 1207 diagnosis: direct uniform motif fusion

## Research question

`G_uniform` (R@10 0.101122, 2505/24772, dynamic-vocab 791/790) is not an untrained average: it trains three 32x32 linear projections under continuous next-item JSD supervision and then applies fixed equal attention. Issue 1207 asks for one new group, `G_direct_uniform`, that removes all learnable projections, attention networks and structural target training, and directly averages the canonical normalized motif views.

## Frozen inputs (evidence)

- Canonical view cache: `results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz`; metadata/contract `results/research/rq2_motif_predictive_value/rq2_dataset_metadata.json`; exact view hashes enforced by `verify_views_contract` (no SVD refit, no sign changes).
- Frozen G_uniform target: `results/research/motifgraphsid/stage5_targets/rq2_G_uniform/manifest.json` reports projection weight norms P4 `6.2636`, K1,3 `5.7646`, C4 `18.1451`, scorer norms `0`, and equal attention over available views.
- Locked continuous supervision candidate tree: `stage2_RQ-VAE/baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq` (1000 epochs, 3x256 codes, structure weight 0.05, 32d, native dynamic vocabulary).

## Competing explanations (before implementation)

- H1 (learned projection necessity): independent SVD coordinates for P4/K1,3/C4 live in different bases; raw averaging cancels/distorts directions, so `G_direct_uniform` should trail `G_uniform` after RQ-VAE/T5. Evidence to date: G_uniform projection norms differ strongly across motifs (C4 18.15 vs P4 6.26), showing the supervised phase transforms views non-trivially.
- H2 (shared canonical basis sufficiency): the three views share item ordering and canonical per-column SVD signs; direct normalized averaging may preserve enough geometry to match or exceed `G_uniform` without task-derived projections. Evidence to date: G_uniform's fixed attention weights are equal on every valid row; only projections are learned.
- H0 (basis ambiguity / null): any difference between direct average and G_uniform is confounded by the lack of canonical alignment between independently signed SVD bases (report as limitation; not a causal isolation of projection scale vs projection supervision).

## Six pre-training admission questions

1. **Problem**: quantify the final generative recommendation performance of a truly untrained direct uniform motif fusion.
2. **Evidence**: G_uniform contains learned projections with differing norms, so its R@10 cannot be attributed to an untrained average.
3. **Mechanism**: compute `u=x/max(||x||,1e-12)`, mask-average available views, then L2-normalize; no projection/attention parameters or optimizer steps.
4. **Distinction from prior groups**: all prior G groups (G_uniform/G/G3-G13) contain learned parameters and/or relation-supervision training; this group removes both entirely and is the issue-mandated control.
5. **Decision metric**: final Stage4 T5 R@10 (primary) with R@5/NDCG@5/NDCG@10, SID collision/occupancy/prefix sharing, target effective rank, and paired validation McNemar/bootstrap against G_uniform and G_full.
6. **Knowledge if negative**: distinguishes whether direct untrained averaging is sufficient for downstream SID learning, while H0 records the basis-alignment limitation. No threshold gate; implementation correctness and full pipeline completion are the acceptance criteria.

## Caveat

Direct averaging of independent SVD coordinates may suffer cancellation; cancellation/zero diagnostics are recorded and no extra alignment/fallback is added per issue.
