# Issue #1053 infrastructure record (FROZEN)

No public component was created, modified or deleted. The hashes below were
computed at the start and recomputed at closure; both values are identical.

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

The fingerprint is `sha256` over sorted `path\0 sha256(file)` entries, excluding
`__pycache__`.

## Reused assets (referenced by hash, not rebuilt)

### Phase 1 targets and Phase 3 g=0 targets

| motif | Phase 1 target | sha256 | Phase 3 g=0 target sha256 |
|---|---|---|---|
| wedge | `results/research/issue501/motif_wedge_coords.npz` | `2b11bac6204666ea1356b1cff62a7b728e239d2757cf521fd3c20bcda6d50c32` | identical |
| m4 | `results/research/issue495/motif_sq_coords.npz` | `adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007` | identical |
| m3 | `results/research/issue488/motif_tri_coords.npz` | `25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1` | identical |
| recip | `results/research/issue956/graphrecip_k64_base_coords.npz` | `e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23` | identical |
| ffl | `results/research/issue498/motif_ffl_coords.npz` | `35653c7341109bd0fd29c92e6aa0483aa3bc2d81631f216a6ea415b93bfa8126` | identical |

### Calibration NPZs

| motif | path | sha256 |
|---|---|---|
| wedge | `results/research/issue572/motif_wedge_curvdiff_coords.npz` | `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57` |
| m4 | `results/research/issue553/motif_m4_curvdiff_coords.npz` | `b04467a7f294c618e5d76d05da7bec3ef349884d3ad179d29b8667af73df27bd` |
| m3 | `results/research/issue572/motif_tri_curvdiff2_coords.npz` | `e8d152d8e01d6c11e79b326290a528780a3cb286ab0410e7717af8fdde21b345` |
| recip | `results/research/issue729/motif_recip_mixed_coords.npz` | `901f4a83b759075e5d3d4e03dfd20d2b7292e23cadc6d69f859eec600d970c2e` |
| ffl | `results/research/issue600/motif_ffl_curvdiff_coords.npz` | `ca2eca4b7bb30e6fe732bec9b7560235a65c1d7c4c3c418e03444538ba44d494` |

No asset was regenerated, copied or renamed. The Phase 3 target files are
bitwise equal to the Phase 1 targets (verified in
`V23_HARM_DIAGNOSIS.json` → `wiring.targets_bitwise_equal`).

## Derived intermediates (gitignored, reproducible)

| file | source | producer |
|---|---|---|
| `results/research/issue1053/codebooks.npz` | Phase 1 `rqvae_best.pth` checkpoints, `rq.vq_layers.0.embed.weight` | `build_codebooks.py` (Stage2 interpreter) |

The checkpoints were opened read-only; their hashes are not used as training
evidence.

## Infra faults

None. No public Infra failure occurred; no `INFRA_FAULTS.md` is needed.
