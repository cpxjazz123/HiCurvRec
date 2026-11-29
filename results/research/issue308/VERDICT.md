# Issue #308 — VERDICT

## Scope

Audit of every complete 2018 Stage2+Stage3 set (four pieces: Stage2 source, checkpoint, item
SIDs, full recall block) and the correlation of SID-layer metrics with Stage3 test R@10. No
retraining; only existing artifacts, the #277 frozen evaluator (`tools/issue252/layer_metrics.py`
sha recorded in `AUDIT_308.json`) on the same 2018 valid population (`valid.parquet` sha
`c6d90d58435f0eac` in `AUDIT_308.json`), same splits and evaluator for all models.

## Counting

| stage | count |
|---|---|
| Ledger-confirmed 2018 archives | **2** (116 brM2, 117 brLH) |
| Actual R2 objects matched by SID sha256 | **2** (116, 117) |
| Locally complete four-piece sets (identity verified) | **8** |
| Protocol-comparable main queue (150 epochs, seed 42, batch 4096, codebook [256,256,256,1], beam 20, 2018 dataset) | **7** |
| Same-SID duplicate Stage3 generation excluded from independence | **1** (beh_rq/34480456: two runs, num_epochs=0 → protocol-inconsistent, listed separately) |

**Backfill (2026-11-30, tool hardened + archived).** At audit time the bucket held 117 numbers /
3,517 objects and only the brM2 and brLH SIDs were archived; the other six four-piece-complete SIDs
(base_rq, rq, rgeo_rq, beh_rq/2ad97bf6, beh_rq/34480456, beh_rq/dcb68899) were missing. All six are
now archived — 118 rgeo_rq, 119 base_rq, 120 rq, 121 beh_rq/2ad97bf6, 122 beh_rq/34480456,
123 beh_rq/dcb68899 — so **8/8 four-piece SIDs are in the R2 bucket** (123 numbers, 3,760 objects).
The uploader gained `--generation` (pin one completed Stage3 run instead of refusing multi-generation
arms) and `--allow-binding-drift` (re-certify a binding whose imported repository sources moved after
the run; the candidate source must still match exactly and the per-file recorded/current hashes are
archived as `binding_drift.json` inside the code directory and recorded in the ledger). Entries
119–123 carry the drift record; 116–118 are clean. Tests: `tests/test_upload_tool.py`.

## Per-model verification

Every main-queue model was verified by SHA-256: the Stage3 record's `sid_sha256`,
`stage2_checkpoint_sha256`, `stage2_export_manifest_sha256` and `archive_binding_sha256` all match
the actual files; the source tree exists; the dataset path is `results/stage0_build_parquet_2018`.
The protocol fingerprint (150 epochs, seed 42, batch 4096, infer 512, codebook [256,256,256,1],
sid_length 4, beam 20, dataset Amazon_2018_Instruments, completed=150, world_size 1) matches for
all seven. Stage3 used the same SID whose export is bound to the Stage2 checkpoint (export
manifest: 0 differing items for the verified runs).

## Main queue (same protocol, same population, n=7)

| model | P | N | C | Hard ER | L2 pos retention | R@10 |
|---|---|---|---|---|---|---|
| base_rq | 0.092161 | 0.009135 | 0.082544 | 10.088 | 0.035928 | 0.084491 |
| rq | 0.127483 | 0.004666 | 0.043237 | 27.321 | 0.054214 | 0.081665 |
| beh_rq/2ad97bf6 | 0.179477 | 0.010712 | 0.087684 | 16.754 | 0.067213 | 0.077184 |
| beh_rq/dcb68899 | 0.153439 | 0.007450 | 0.046362 | 20.596 | 0.058171 | **0.103585** |
| rgeo_rq | 0.153278 | 0.006950 | 0.046059 | 22.055 | 0.059139 | 0.080656 |
| brM2_rq | 0.152793 | 0.007170 | 0.054626 | 21.311 | 0.058857 | 0.080817 |
| brLH_rq | 0.158041 | 0.007450 | 0.043237 | 21.214 | 0.059785 | 0.078274 |

## Correlations with Stage3 R@10 (n=7; Spearman primary, Pearson secondary, leave-one-out)

| metric | Spearman ρ | p | Pearson r | LOO ρ range | sign stable |
|---|---|---|---|---|---|
| **L2 positive retention** | **−0.893** | **0.0068** | −0.153 | [−1.00, −0.83] | yes |
| P | −0.643 | 0.119 | −0.120 | [−1.00, −0.43] | yes |
| L3 positive retention | −0.571 | 0.180 | −0.029 | [−0.94, −0.31] | yes |
| conditional enrichment bits | −0.571 | 0.180 | +0.054 | [−0.89, −0.37] | yes |
| N | −0.107 | 0.819 | −0.118 | unstable | no |
| C | −0.054 | 0.908 | −0.239 | unstable | no |
| Hard ER | −0.071 | 0.879 | −0.022 | unstable | no |
| NDCG@10 (Stage3 output, trivial control) | +0.821 | 0.023 | +0.985 | positive | yes |

## Findings

1. **The SID-layer metrics do not predict Stage3 R@10 in this cohort; the prefix-retention metric
   inverts.** L2 positive retention has a significant negative Spearman ρ = −0.893 (p = 0.0068),
   stable under leave-one-out. P is negative (ρ = −0.643) and sign-stable but not significant at
   n=7; N/C/Hard ER show no monotone association.
2. The apparent driver is the model-level spread: the highest-R@10 model (beh_rq/dcb68899,
   0.103585) has mid P (0.153) and the highest P model (beh_rq/2ad97bf6, 0.179) has the second
   lowest R@10 (0.077). The #306 LH arm fits the same pattern (high P 0.15804, R@10 0.078274).
3. This is an observational, n=7, single-dataset (2018) result; no causal claim. The models share
   branch families, so the correlation cannot be attributed to any one mechanism. A protocol-
   inconsistent set (beh_rq/34480456, num_epochs=0 reruns: 0.004642 / 0.080090) is excluded from
   the queue and listed separately.

## Deliverables

* `AUDIT_308.json` — per-model identity verification, protocol fingerprints, correlations.
* `TABLE_308.json` — the main-queue table.
* `SCATTER_308.png` / `SCATTER_308.svg` — P and L2 retention vs R@10 scatter with model labels.
* `R2_AUDIT_308.json` — the actual-R2-object audit (117 numbers, 3,517 objects; 2 matches).
* `audit_308.py`, `r2_audit_308.py` — recomputation scripts.

## All eight four-piece models (n=8, includes beh_rq/34480456)

Requested analysis over every four-piece-complete 2018 SID (the protocol-inconsistent
beh_rq/34480456 included, marked as a hollow point in `SCATTER_308_N8.png`).

| metric | Spearman ρ | p | Pearson r | LOO ρ range | sign stable |
|---|---|---|---|---|---|
| **L2 positive retention** | **−0.905** | **0.0020** | −0.190 | [−0.96, −0.86] | yes |
| **P** | **−0.738** | **0.0366** | −0.170 | [−0.96, −0.61] | yes |
| L3 positive retention | −0.595 | 0.120 | −0.056 | [−0.82, −0.46] | yes |
| conditional enrichment bits | −0.548 | 0.160 | +0.037 | [−0.86, −0.36] | yes |
| N | −0.333 | 0.420 | −0.181 | [−0.54, 0.00] | yes (weak) |
| C | −0.144 | 0.734 | −0.271 | unstable | no |
| Hard ER | +0.048 | 0.911 | +0.016 | unstable | no |
| NDCG@10 (Stage3 output, trivial control) | +0.810 | 0.015 | +0.985 | positive | yes |

The added model (beh_rq/34480456: P 0.1763, L2 retention 0.0639, R@10 0.080090) is consistent with
the direction and makes **P significant at n=8 (ρ = −0.738, p = 0.0366)**; L2 positive retention
stays the strongest (ρ = −0.905, p = 0.0020). Pearson stays weak (|r| ≤ 0.19) — the relation is
monotone, not linear. Observational, n=8, single dataset, shared branch families; no causal claim.

Artifacts: `AUDIT_308.json` (`correlations_all_complete`, `table_all`),
`SCATTER_308_N8.png/svg`.

## Rigorous n=8 statistics (permutation 10,000 + user-level bootstrap 5,000)

| metric | ρ | p (permutation) | bootstrap 95 % CI | Pearson r | LOO ρ | sign stable |
|---|---|---|---|---|---|---|
| **L2 positive retention** | **−0.905** | **0.0040** | [−1.00, −0.39] | −0.190 | [−0.96, −0.86] | yes |
| **P** | **−0.738** | **0.0441** | [−1.00, +0.05] | −0.170 | [−0.96, −0.61] | yes |
| L2 negative retention | −0.643 | 0.096 | [−1.00, +0.18] | −0.332 | [−0.89, −0.46] | yes |
| L3 positive retention | −0.595 | 0.129 | [−1.00, +0.19] | −0.056 | [−0.82, −0.46] | yes |
| conditional enrichment bits | −0.548 | 0.173 | [−1.00, +0.34] | +0.037 | [−0.86, −0.36] | yes |
| N | −0.333 | 0.428 | [−0.97, +0.62] | −0.181 | [−0.54, 0.00] | yes (weak) |
| L3 negative retention | −0.238 | 0.580 | [−1.00, +0.78] | −0.323 | unstable | no |
| C | −0.144 | 0.742 | [−0.92, +0.79] | −0.271 | unstable | no |
| Hard ER | +0.048 | 0.934 | [−0.62, +0.90] | +0.016 | unstable | no |
| distinct L2 prefixes | +0.262 | 0.540 | [−0.66, +0.92] | +0.242 | unstable | no |
| distinct L3 triples | +0.144 | 0.736 | [−0.78, +0.92] | +0.271 | unstable | no |
| Stage3 R@5 (control) | +0.929 | 0.002 | [+0.42, +1.00] | +0.989 | [+0.89, +1.00] | yes |
| Stage3 NDCG@10 (control) | +0.810 | 0.023 | [+0.11, +1.00] | +0.985 | [+0.71, +0.96] | yes |

The permutation test confirms **L2 positive retention (p = 0.0040)** and **P (p = 0.0441)** as the
two significant negative associations; the bootstrap CI for P touches zero at the upper end, so its
significance rests on the permutation/LOO stability rather than the CI alone. All other
associations are non-significant or unstable. Observational, n=8, no causal claim.
