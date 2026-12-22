# Issue #1211 Report — SID Ranking Surrogate Prototype (Amazon 2018)

## 1. Bottom line

- **Executable prototype delivered** in `tools/research/sid_ranking_surrogate/`
  with feature builders A/B/C, single-metric baselines, Ridge regression,
  logistic pairwise ranking surrogate, grouped CV, hard-sample weighting and
  offline label-budget replay.
- **Real 2018 artifact audit delivered** in
  `results/research/sid_ranking_surrogate/ARTIFACT_INDEX.json`:
  477 Stage3 `test_final.json` runs, 475 verified, 441 unique SID hashes,
  2 excluded for identity/code violations, 45 families/CV groups.
- **Real supervised evaluation is EVIDENCE INSUFFICIENT**: 0/441 candidates
  have an identity-bound T5 **validation-split** Recall@10 label. All 477
  runs recorded `stage3_input_config.no_eval = true`; adjacent
  `training_metrics.jsonl` scans found zero validation metric events. The only
  T5 validation labels found elsewhere are four `Amazon_2023_Instruments` rows
  in `results/research/issue262/MATRIX.json`, forbidden as 2018 evidence.
- Per the Issue fallback clause, historical `test_final` test Recall@10 is
  recorded only as a test artifact. It was **never** used as a training label,
  tuning target, candidate selector, or hidden validation proxy.
- A **synthetic fixture** (explicitly marked
  `synthetic_pipeline_fixture_not_real_T5_labels`) proves the optimization,
  grouped-CV and replay paths execute; no scientific ranking conclusion is
  claimed from it.
- A concrete next-step label list and budget suggestion is in
  `VALIDATION_LABEL_CANDIDATES.json`: 136 strict-protocol, gate-pass candidates
  across 13 families all have an existing Stage3 checkpoint; a proposed
  27-candidate first batch (up to 3 per family by SID SHA, never selected by
  test metrics) is listed for separate authorization.

## 2. Data audit

Source: `results/research/sid_ranking_surrogate/ARTIFACT_INDEX.json`
(produced by `audit` in 21.3 s; `INFRA_MODE = FROZEN`).

### 2.1 Dataset and split assets

| Asset | Path | Rows | SHA256 prefix |
|---|---|---:|---|
| catalog | `results/stage0_build_parquet_2018/items.parquet` | 9,922 items | `bec0dd07` |
| train | `results/stage0_build_parquet_2018/train.parquet` | 131,837 rows / 24,772 users | `813b24be` |
| valid | `results/stage0_build_parquet_2018/valid.parquet` | 24,772 rows / 24,772 users | `c6d90d58` |
| test | `results/stage0_build_parquet_2018/test.parquet` | 24,772 rows / 24,772 users | `d878decb` |
| stage-1 embeddings | `stage1_GeneEmbedding/output_2018/sentence_t5.npy` | 9,922×768 | `92034551` |

Full hashes are in `ARTIFACT_INDEX.json#summary.dataset_assets`.

### 2.2 Stage3 run inventory and exclusions

| Metric | Count |
|---|---:|
| 2018 `test_final.json` files found | 477 |
| Runs verified (SID file exists, SHA-256 matches, table valid) | 475 |
| Excluded | 2 |
| Unique verified SID SHA-256 candidates | 441 |
| Candidate with repeated runs sharing the same SID SHA | 29 |
| Repeated-SID candidates whose test metric spread > 0 | 18 |
| Families / leakage-safe CV groups | 45 / 45 |
| Duplicate L3-partition groups | 0 |
| Duplicate L2-partition groups | 2 |

Exclusions:

1. `TIGER_2018_graphrecip_v40_l1cap_rq` — illegal layer-1 code `311` with
   256-code capacity (`invalid_sid`).
2. `TIGER_2018_guided_rq` (`Dec-01-2026_20-32-04`) — declared SID SHA-256
   `fbb9a8…` vs actual file `8c1b1d…` (`sid_sha256_mismatch`).

Each verified candidate record contains SID path/SHA, arms, family, CV group,
checkpoint paths + existence, Stage2 run/source/export/archive paths, Stage3
run ID, protocol invariants/fingerprint, vocab rule
(`vocab_size`, `eos_token_id`, `pad_token_id`, `n_user_tokens`, `sid_length`,
`codebook_size`), `gate` verdict (collision, layer utilization, fail reasons),
and test metric provenance path + `test_final` SHA. Hist grammar: all 477
configs declared `codebook_size=(256,256,256,1)`; dynamic vocabularies varied
across runs (e.g., `vocab_size=808`, `eos=807`, `n_user_tokens=1`).

### 2.3 Protocol cohorts and #1209 gate

| Slice | Candidate count |
|---|---:|
| Strict deterministic protocol (any run: `deterministic=true`, `fast=false`, `compile=false`, 150 epochs, seed 42, `no_eval=true`) | 227 |
| Strict protocol AND #1209 gate pass | 136 |
| Strict protocol AND gate pass AND separate families | 13 |
| Gate pass (all protocols) | 283 |
| Gate fail (all protocols) | 158 |
| Strict-protocol run count in strict cohort | 246 runs / 6 distinct protocol fingerprints |

`strict_protocol` is still heterogeneous in trainer hash/world size/infer
batch; strict comparisons must additionally match `protocol_fingerprint`
(recorded per run). The 136 strict+gate-pass candidates are listed with
existing checkpoints in `VALIDATION_LABEL_CANDIDATES.json`.

### 2.4 Validation label audit

| Check | Result |
|---|---|
| `validation_recall@10` or validation keys in 2018 `test_final.json` | 0 files (keys: only `test_recall@5/10`, `test_ndcg@5/10`) |
| Validation metric events in adjacent `training_metrics.jsonl` | 0 files |
| External identity-bound validation records | 4 rows, all `Amazon_2023_Instruments` (`issue262/MATRIX.json`), unusable for 2018 |
| Usable 2018 validation labels | **0 / 441 candidates** |
| Label coverage | **0.0** |

**Policy enforced by code**: `validate_label_ledger` requires
`schema=genrec.sid_ranking_surrogate.labels/1`,
`label_kind=validation_recall@10`, `evaluation_split=valid`, matching dataset,
known candidate SIDs, finite labels in [0,1], and rejects fixture/synthetic
labels. Running `train` with the empty real ledger exits with code 3
(`LABEL_LEAKAGE_REJECTED: label ledger is empty`); log in
`evidence/train_refused.txt`.

## 3. Feature representation (all computed for 441 real SIDs)

Features are computed for **every** candidate from its SID table and frozen
training interactions only. No valid/test interaction, T5 attention/logit,
prediction or metric is read. Total 63 features: 39 structural, 9 behaviour,
15 sequence.

### A. Codebook / discrete structure (39 features)

- Per quantisation layer (1–3): utilization (`distinct/256`), entropy bits,
  normalized entropy, effective code count `2^H`, Gini, max bucket fraction,
  top-10 bucket share.
- Prefix branching: mean/max distinct next-layer codes per L1/L2 prefix.
- Cumulative prefix collision at L1/L2/L3; `gate_overall_collapse = collision_l3`;
  `gate_layer_utilization_min`.
- Fourth SID column handled **separately as collision disambiguation**, never
  a quantization layer: distinct suffix count, suffix entropy, max suffix
  bucket, item fraction in colliding 3-code groups, mean/max collision-group
  size, uniqueness-within-collision-group fraction, full-SID collision.
- `#1209` gate verdict computed from real SID tables: collapse `<0.40` AND
  every layer utilization `>=0.50`. Quant error / effective rank are marked
  `null` with missing reason (checkpoint/torch diagnostics not computed by the
  CPU prototype).
- Permutation invariance: every feature uses counts/equality only, not code
  IDs. Unit test applies an independent random bijection per layer (and to
  disambiguation values) and asserts identical features.

### B. Behaviour relevance (9 features)

Fixed frozen-train context (`BehaviorContext`, seed 42):

- Canonical user sequences reconstructed from `train.parquet` longest history
  plus target (24,772 users).
- Deterministic user split: 19,818 fit / 4,954 internal-holdout (20%).
- 3,000 support pairs = most frequent adjacent co-occurrence pairs on fit
  users; 3,000 control pairs matched on endpoint popularity deciles, disjoint
  from observed/support pairs; same pair budget across all SIDs.
- Next-purchase distribution per item from fit transitions; pair behaviour
  similarity = cosine of outgoing transition distributions.
- Features: support/control mean shared-prefix length (over 3 quantisation
  layers), absolute lift, ratio lift, per-L1/L2/L3 lift, Spearman correlation
  between shared-prefix length and next-purchase distribution cosine, and
  popularity-stratified weighted within-bucket Spearman.

### C. Sequence predictability (15 features)

Same fit/holdout user split and fixed sampled transition budgets: 40,000 fit /
8,000 holdout transitions (sorted deterministic sampling).

- For each quantisation layer `l`, predict next item's code at layer `l` from
  the previous item's SID prefix of length `l+1`, back off to shorter prefixes
  and finally the marginal; Laplace `alpha=1`, context minimum count `2`.
  Tied argmax has no permutation-invariant winner and predicts sentinel `-1`.
- Computed on holdout train-internal transitions: conditional NLL bits,
  NLL gain over marginal, top-1 accuracy, backoff rate for L1/L2/L3; plus
  full-ID summed NLL, full-ID NLL gain and exact full-ID accuracy.
- This is a SID-only transition model; no T5 signal is used.

Feature extraction run: 441/441 candidates, 0 errors, 31.87 s wall/CPU,
mean 0.070 s/candidate (min 0.040, max 0.551), peak RSS 841 MB
(`evidence/features.txt`, `FEATURES.json#timing`). Some structural fields are
constant by construction (`full_sid_collision=0`, disambiguation uniqueness
fraction `=1` where valid) and are retained as diagnostics.

## 4. Models and ranking objective

Implemented in `tools/research/sid_ranking_surrogate/models.py`:

1. **Single-metric rankings** with predeclared directions for e.g.
   `gate_layer_utilization_min`, `gate_overall_collapse`, `l1/l2/l3_utilization`,
   `collision_l3`, behaviour prefix lift, sequence NLL/accuracy.
2. **Ridge regression baseline** with median imputation + standardisation
   fitted inside each training fold.
3. **Core pairwise ranking surrogate**: linear shared scorer
   `s_theta(S) = w^T x(S)` trained by logistic pairwise loss
   `mean(softplus(-y_ij (s_i - s_j))) + 0.5*l2*||w||^2`, `y_ij = sign(R_i - R_j)`
   for non-tied pairs. Pairs are capped per family-pair category
   (`PAIR_CAP_PER_GROUP_PAIR=2000`) and globally if configured to prevent one
   large family dominating O(N²) pairs. Pair diagnostics record training pairs,
   unique candidates, ties and near pairs.
4. **Tie / near-tie policy**: exact ties (`|ΔR| <= 1e-12`) are excluded;
   near pairs (`|ΔR| <= 0.001`) get predeclared weight `0.5`; near-pair
   accuracy is reported separately so small differences are not treated as
   hard noise-free labels.
5. **Hard-sample learning**: inside each outer grouped-CV training fold,
   grouped inner OOF Ridge scores identify wrong/low-margin pairs; hard pairs
   receive weight boost `2.0` (`hard_fraction=0.25`). Outer held-out family
   labels are never used for hard mining. Strategies compared: uniform,
   balanced, hard.
6. **Model serialization**: JSON model with feature names, pipeline medians/
   means/stds, weights and config (`fixture_demo_model.json` for the synthetic
   fixture; no real-data model weights exist because labels are absent).

## 5. Hard-sample analysis

**Real 2018**: unavailable. Out-of-fold misorder identification and feature
conflict reporting require real validation labels; fabricating examples from
test metrics is forbidden. `HARD_SAMPLE_ANALYSIS.json` records
`UNAVAILABLE_NO_VALIDATION_LABELS`.

**Synthetic fixture only** (`FIXTURE_DEMO.json`, 40 candidates, 10 families,
63 features, clearly synthetic):

| Variant | Kendall tau-b | Pairwise acc | Near-pair acc | Top-1 hit | Top-1 regret |
|---|---:|---:|---:|---:|---:|
| Ridge all | 0.877 | 0.938 | 0.684 | true | 0.0 |
| Pairwise uniform all | 0.887 | 0.944 | 0.579 | true | 0.0 |
| Pairwise balanced all | 0.887 | 0.944 | 0.579 | true | 0.0 |
| Pairwise hard all | 0.885 | 0.942 | 0.592 | true | 0.0 |
| Single L1 utilization | 0.508 | 0.754 | 0.579 | true | 0.0 |
| Single behaviour prefix lift | 0.392 | 0.696 | 0.500 | false | 0.00331 |
| Single sequence accuracy | 0.687 | 0.844 | 0.553 | false | 0.00268 |

Ablations (pairwise balanced): sequence-only tau 0.754, behaviour-only 0.433,
structural-only 0.403. Hard strategy flagged 1,606 pair instances across folds
and improved fixture near-pair accuracy by +0.013 at essentially unchanged
tau-b (−0.003); this is a pipeline sanity check, **not** scientific evidence
for real T5 ordering.

## 6. Strict evaluation and offline budget replay

### Evaluation design

- Group key = `cv_group`, which unions family, exact SID hash, same 3-code
  partition and same 2-code partition. No family/derived SID crosses folds.
- Leave-one-family-out when groups <= 10; balanced deterministic grouped folds
  otherwise. Imputation, standardisation, model fitting, hard-pair mining and
  any selection happen inside the training fold only.
- Metrics implemented: Kendall tau-b, Spearman, pairwise accuracy (all/near/
  far), Top-1 hit, Top-1 regret, Top-3 contains best, group bootstrap 95% CIs
  when >=3 groups, per-fold reports. `grouped_folds` and label-perturbation
  test confirm held-out family labels do not affect its OOF scores.
- **Real 2018 result: NOT RUN — evidence insufficient (0 validation labels).**
  No metric is reported or inferred from test metrics.

### Offline label-budget replay

`replay.py` fixes pool/initial set/budget and compares random, single-metric,
static surrogate, adaptive surrogate, adaptive UCB and deterministic
exploration+exploitation hybrid; strategies only see labels via `reveal()`.
Evaluator computes regret afterwards from full labels. Real 2018 replay is
`UNAVAILABLE_NO_VALIDATION_LABELS`; fixture replay (40 candidates, 6 initial,
12 reveals) is in `FIXTURE_DEMO.json` and is not an online Agent/T5 cost
experiment.

## 7. CPU timing and memory

| Operation | Wall/CPU | Peak RSS | Evidence |
|---|---:|---:|---|
| 2018 artifact audit (477 runs, 454 SID tables) | 17.9 s inside CLI (21.3 s process wall) | 858 MB | `evidence/audit.txt`, `ARTIFACT_INDEX.json` |
| Feature extraction 441 SIDs (63 features) | 31.87 s total; 0.070 s/SID mean | 841 MB | `evidence/features.txt`, `FEATURES.json#timing` |
| Synthetic fixture training/CV/ablations/replay | 1.57 s | 866 MB | `FIXTURE_DEMO.json` |
| Single-SID extraction + single-metric score | 1.71 s extraction; 1.7e-5 s score | 857 MB | `SCORE_EXAMPLE.json` |
| Single-SID extraction + fixture model score | 0.60 s extraction; 8.4e-5 s score | 873 MB | `SCORE_MODEL_EXAMPLE.json` |
| Unit tests | see final log | — | `evidence/pytest_final.txt` |

## 8. Commands and deliverables

```bash
# 1) Audit artifacts and label status
python3 -m tools.research.sid_ranking_surrogate.cli audit \
  --out results/research/sid_ranking_surrogate/ARTIFACT_INDEX.json

# 2) Build features for every verified candidate
python3 -m tools.research.sid_ranking_surrogate.cli features \
  --artifacts results/research/sid_ranking_surrogate/ARTIFACT_INDEX.json \
  --out results/research/sid_ranking_surrogate/FEATURES.json

# 3) Real training is fail-closed while labels are missing:
python3 -m tools.research.sid_ranking_surrogate.cli train \
  --features results/research/sid_ranking_surrogate/FEATURES.json \
  --labels results/research/sid_ranking_surrogate/LABEL_STATUS.json \
  --out-dir results/research/sid_ranking_surrogate/real_training_refused

# 4) Executable prototype verification on synthetic fixture (NOT T5 labels):
python3 -m tools.research.sid_ranking_surrogate.cli demo-fixture \
  --features results/research/sid_ranking_surrogate/FEATURES.json \
  --out-dir results/research/sid_ranking_surrogate

# 5) Score a new SID file without training T5 (example output SCORE_EXAMPLE.json):
python3 -m tools.research.sid_ranking_surrogate.cli score \
  --sid-file results/stage2_RQ-VAE/TIGER_2018_letter4_rq/item_sids.json \
  --metric beh_prefix_lift_abs \
  --out results/research/sid_ranking_surrogate/SCORE_EXAMPLE.json

# 6) Score with a model JSON (weights schema; current example file is fixture-only):
python3 -m tools.research.sid_ranking_surrogate.cli score \
  --sid-file results/stage2_RQ-VAE/TIGER_2018_letter4_rq/item_sids.json \
  --model results/research/sid_ranking_surrogate/fixture_demo_model.json \
  --out results/research/sid_ranking_surrogate/SCORE_MODEL_EXAMPLE.json
```

Example result for step 5: SID SHA `0fa4325e…`, gate pass computed, score
`0.242` (`beh_prefix_lift_abs`, direction +1), no T5 training. Step 6 proves
model loading/scoring and returns a finite score; its weights are explicitly
marked synthetic fixture, not research weights.

Deliverable index:

| File | Purpose |
|---|---|
| `ARTIFACT_INDEX.json` | full artifact audit, per-run provenance, label status, gate and vocab rules |
| `GROUPS.json` | leakage-safe family/CV-group assignment and near-duplicate groups |
| `FEATURES.json` | all 63 features for 441 verified SIDs + context/timing |
| `LABEL_STATUS.json` | explicit missing-validation-label ledger (empty, fail-closed) |
| `VALIDATION_LABEL_CANDIDATES.json` | 136 strict+gate candidates with existing checkpoints + 27-candidate proposed batch/budget |
| `FIXTURE_DEMO.json`, `fixture_demo_model.json` | synthetic executable training/eval/replay proof (not T5 labels) |
| `HARD_SAMPLE_ANALYSIS.json` | real status unavailable; fixture hard-pair diagnostics |
| `SCORE_EXAMPLE.json`, `SCORE_MODEL_EXAMPLE.json` | new-SID scoring examples |
| `evidence/*.txt` | command logs with timings/exit codes and final pytest output |

## 9. Limitations and next step

- No real-data model weights or real ranking metrics are claimed: missing
  validation labels make supervised fitting impossible under the Issue policy.
- The 136 strict-protocol/gate-pass candidates across 13 families have existing
  Stage3 checkpoints. To obtain real labels, a separately authorized
  inference-only validation evaluation is needed; 27 candidates are proposed in
  `VALIDATION_LABEL_CANDIDATES.json` (up to 3 per family by SID SHA, independent
  of test metrics). Budget is an order-of-magnitude `<1 GPU-hour` estimate
  conditional on an evaluation-only harness and existing checkpoint loading;
  it must be confirmed after authorization.
- Do not treat fixture metrics as evidence for real SID quality; do not use
  `test_final` test Recall@10 as labels.
