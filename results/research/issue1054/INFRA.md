# Issue #1054 infrastructure record (FROZEN)

No public component was created, modified or deleted. The five Phase 3 candidate
trees were changed as authorized by the issue; `model/*.py` was not touched.

## Public component fingerprints

| component | files | sha256 (start = end) |
|---|---:|---|
| `tools/iteration/` | 21 | `2606824af013e26547e812c5ee90a0e42353e3fa6354bd64c0e384c699fb63ec` |
| `tools/research/stage2/` | 54 | `2550518b6c728a42f74fc689b46825e797152a0227c923a07856c0d243413f64` |
| `tools/research/verification/` | 6 | `df18eae75e78d2fcc10a98f93b17461720960323556e954af01d44b5678d9f9a` |
| `stage3_T5Train/train_HG-Rec.py` + `sid_beam_search.py` | 2 | `b58ff6c498172fa6363c897ae07f0d6c0a26c1cdbe778e8b51f75baa200a5aa2` |
| `assets/manifest.json` | 1 | `37f12dbc4b77e54d9b5cd874c6ba2fbf0b775ab5d86f528e7a4f926e97a496b6` |
| `CLAUDE.md` | 1 | `96dd6b08a9a4b1208a43fa1999a84c849b91e0f9d5318f03bbf1a706334ceeee` |
| `complete-open-issue` skill | 1 | `6aefcc8a43047f8e78fac8dac7b4ba106483270e7b8b288da0801d5e4bd38c39` |

Fingerprint = `sha256` over sorted `path\0 sha256(file)` entries, excluding
`__pycache__`.

## Reused assets (by hash, not rebuilt)

The five Phase 1 targets and the five calibration NPZs are the same files reused
by #1053; their SHA-256 values are recorded in
`results/research/issue1053/INFRA.md` and re-verified in `target_sha.json`.
The five Phase 3 `g=0` targets remain bitwise equal to the Phase 1 targets.

| motif | Phase 1 target sha256 | Phase 3 g=0 sha256 |
|---|---|---|
| wedge | `2b11bac62046…` | identical |
| m4 | `adda84ae5a0f…` | identical |
| m3 | `25cc820cd78e…` | identical |
| recip | `e0bb9189e6db…` | identical |
| ffl | `35653c734110…` | identical |

No target file was written, renamed or rebuilt. The ON evidence targets live
under `results/research/issue1054/{on_targets,direct_on_targets}/`.

## Candidate-tree changes (authorized implementation)

| tree | changes |
|---|---|
| all 5 | `gate.py` (identical), `gated_target.py` (identical), `probe_harness.py` (identical), `train_rqvae.py` wiring |
| recip | `geokernel_v36_recip` → `geokernel_v23_recip`; undirected graph lineage; `geokernel_v23_recip.py` identity hashes aligned to Phase 1 |

`model/*.py` 20/20 byte-identical (`model_zero_diff.json`).

## Infra faults

None. No public Infra failure occurred; no `INFRA_FAULTS.md` is needed.
