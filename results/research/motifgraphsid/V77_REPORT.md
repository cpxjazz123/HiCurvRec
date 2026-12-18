# MotifGraphSID v77 Diagnostic: Candidate-Level Export Fidelity Verification

Status: **diagnostic-only; no formal Stage2/Stage3 training.**
Round: 79/100. Output JSON:
`results/research/motifgraphsid/V77_EXPORT_FIDELITY_AUDIT.json`
(sha256 `08f71ee365bcec46cfb0f08fa2a413bea967a5a869043140c697414d5c90d2bd`).
Script: `results/research/motifgraphsid/audit_v77_export_fidelity.py`.

## 1. Scope and leakage boundary

- Inputs: frozen v75 candidate tree (read-only), temporary repo-local copy
  under `results/research/motifgraphsid/_tmp_v77_export_fidelity/` (deleted
  before exit), v75 Stage2 checkpoint `rqvae_best.pth`, framework-final
  `item_sids.json`, trainer backup `item_sids.trainer.json`, original
  `export_manifest.json`, and catalog Stage1 embeddings
  `stage1_GeneEmbedding/output_2018/sentence_t5.npy`.
- No `train.parquet`/`valid.parquet`/`test.parquet` labels were read; no formal
  GPU training or Stage3 run was started.
- `export_check` replay was run with `CUDA_VISIBLE_DEVICES=""` (CPU) and
  `rewrite=False`; before/after file hashes confirm no framework/run artifact
  was modified.

## 2. Stage4 MCP refresh (required this round)

Called:

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v75_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

Exit `0`; bundle path
`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`,
sha256 `7fdeff9b98df2ea47ef9f598fa02d651c7f4a960c79e2dd905aed3df33a27a55`
(unchanged from round 78; already embeds `STAGE3_RESULT_v75`).

| Stage4 metric (v75 vs v3) | Value |
|---|---|
| validation paired top-10 | 1485 vs 806, delta **+2.745pp**, `p=2.019e-121`, CI `[2.5026, 2.9636]pp`, discordant `806/127`, `n=24734` |
| top-5 | 1337 vs 612, **+2.931pp**, `p=9.354e-164`, CI `[2.6967, 3.1697]pp`, discordant `782/57` |
| top-1 | 513 vs 270, **+0.982pp**, `p=5.146e-27`, CI `[0.8086, 1.1564]pp`, discordant `384/141` |
| SID layers | L1 146 vs 46 (collision `.985285 vs .995364`); L2 6729 vs 4276 (`.321810 vs .569039`); L3 9587 vs 9482 (`.033763 vs .044346`) |
| migration | L1 `.015723`; L2 `0`; L3 `0`; full `0` |
| target geometry | overlap@10 `.4694`; effrank `24.600 vs 25.313`; mean pair cos `.036604 vs .114722`; mask agreement `1.0` |

## 3. Before/after audit

### 3.1 Original frozen v75 tree (DEFAULT = euclidean)

- `distances/__init__.py`: `DEFAULT = "euclidean"`.
- `train_rqvae.py` module `DISTANCE` module: `distances.hyperbolic_distance`.
- `export_check._build_model` built model VQ layer distance module:
  **`distances.distance` (Euclidean)** — `trainer.DISTANCE` is ignored because
  `_build_model` constructs `RQVAE(config)` without a `distance=` argument and
  falls back to `build_distance()` → `DEFAULT`.
- `export_check.check(..., rewrite=False)` vs framework-final
  `item_sids.json`: `differing_items=0`, `same_l1=1.0`, `same_l3=1.0`,
  `tokens_match=true`, `rewritten_from_checkpoint=false` (the framework SID was
  already produced by the Euclidean re-export during the original launch).
- `export_check.check(..., rewrite=False)` vs trainer backup
  `item_sids.trainer.json` (sha256
  `58a612c8bf77f3904c510b820c7de1f9a7760745391ab1a8879aed87c20936d8`):
  **`differing_items=182`**, `same_l1=.995263`, `same_l3=.981657`,
  `original_differing_items=182`, `tokens_match=false`.

### 3.2 Temporary patched copy (DEFAULT = hyperbolic_lorentz)

- Temporary copy:
  `results/research/motifgraphsid/_tmp_v77_export_fidelity/TIGER_2018_motifgraphsid_v75_hyperbolic_rq_defaultfix`
  (removed before exit; `temporary_parent_exists_after=false`,
  `temporary_tree_exists_after=false`).
- Only diff line:
  `-DEFAULT = "euclidean"` → `+DEFAULT = "hyperbolic_lorentz"`; verified
  `only_distance_default_changed=true`.
- `train_rqvae.py` module `DISTANCE` module:
  `distances.hyperbolic_distance`.
- `export_check._build_model` built model VQ layer distance module:
  **`distances.hyperbolic_distance`**.
- `export_check.check(..., rewrite=False)` vs framework-final
  `item_sids.json`: `differing_items=182`, `same_l1=.995263`,
  `same_l3=.981657`, `tokens_match=false` (expected: framework table was the
  earlier Euclidean rewrite).
- `export_check.check(..., rewrite=False)` vs trainer backup
  `item_sids.trainer.json`: **`differing_items=0`**, `same_l1=1.0`,
  `same_l3=1.0`, `tokens_match=true`, `original_differing_items=0`.

### 3.3 File/hash invariance and cleanup

- Before/after checkpoint, framework SID, trainer backup, and export manifest
  sha256s are identical (`hash_invariance=true`).
- Temporary copy deleted (`temporary_parent_exists_after=false`).
- No framework source (`tools/`) or historical candidate/result tree was
  modified.

## 4. Regression/spec note for future non-Euclidean metric candidates

Future MotifGraphSID candidate trees that select any non-default distance metric
must align the tree's `distances.DEFAULT` with the selected metric (or otherwise
ensure the export model receives the injected metric) so
`tools.stage2_identity.export_check` reconstructs the same tokenizer and never
silently rewrites the exported SID with Euclidean assignments.

Required candidate tests/checks:
1. Assert `distances.DEFAULT` equals the selected metric name and
   `build_distance()` returns the intended metric callable.
2. Assert `export_check._build_model(tree, trainer, ...)` (or equivalent
   reconstruction) produces a model whose `rq.distance` and all
   `vq_layers[*].distance` are the intended metric callable.
3. Assert export reproduction against the trainer's own SID table differs on
   zero items before Stage3; require `export_manifest.json` to report
   `rewritten_from_checkpoint=false`/`original_differing_items=0` for future
   non-default metric candidates.
4. Historical v75 remains untouched; its formal Stage3 evidence is flagged as
   invalid for hyperbolic SID evaluation and is not rerun (CLAUDE §19g).

## 5. Mechanism decision

- The candidate-level fix is proven, but this round does not create a new
  formal candidate or rerun v75 (same mechanism/seed duplicate forbidden).
- The raw c=1 tangent hyperbolic quantization distance remains near
  order-isomorphic to Euclidean on actual latent/codebook scales
  (`V76_ASSIGNMENT_METRIC_DIAGNOSTIC.json`); no structurally non-order-isomorphic
  hyperbolic mechanism is yet justified by evidence.
- Next diagnostic step (v78, no formal training): audit hyperbolic vs Euclidean
  distance/rank equivalence on frozen unit-radius targets and trained readout
  outputs across the best arms (v3/v38/v41/v54/v72/v74/v75), quantify radial
  variation, and determine whether any non-tunable hyperbolic mechanism can
  change ordering/ranking structure rather than only boundary tie flips; output
  `V78_HYPERBOLIC_RANK_EQUIVALENCE_AUDIT.json` and report, then either write a
  concrete evidence-backed v79 mechanism spec or document branch closure while
  keeping the loop `continue`.
