# Issue #1149 report - v60b evidence-chain repair

**Verdict: `INERT_READOUT` (negative mechanism gate). No training.**

## Repairs completed

- `shape_mode`/`offline_precheck` interface unified; precheck runs from clean
  code with no `KeyError: 'delta'`.
- `model/*.py` is 4/4 identical to
  `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model/` (includes
  `random_state=42` and `return_quantized`).
- Frozen L1 equals authoritative Phase-1 SID `221404d6...`: **0/9,922
  mismatches**.
- Real `optimizer.step()` test asserts L1 tokens and L1 codebook unchanged.
- `half_split_components`, `permuted_u`, and trainer arm selection are wired;
  no training run is performed.
- Evidence hashes/counts are regenerated from the final files.

## Offline measurements

| metric | value |
|---|---:|
| components / edges | 235 / 3,578 |
| signed weight degree rho | 0.050931 |
| beta-zero components | 220/235 = 93.617% |
| active items (valid / all) | 1,580/2,052 = 76.998% / 15.924% |
| clip tie fraction | 0.099217 |
| Delta max | 0.831233 |
| P0 Delta max | 8.77e-10 |
| Laplacian row-sum max | 1.71e-13 |
| readout LS fit items | 1,024 |
| readout residual ratio | **0.903233** |
| **readout absorbability** | **0.096767 < 0.10** |

## Decision

The readout cannot linearly absorb the per-item target at the required 0.10
level. Per the contract, this is `INERT_READOUT`: do not train, do not tune, do
not run Stage3 reranking. The mechanism result is recorded as a negative.

## Correction (Issue #1150)

The earlier `INERT_READOUT` used the absorbed fraction. The corrected
non-absorbable ratios are 0.935578 (first minibatch) and 0.903233 (1,024
valid items), both above the 0.10 gate; status is **PASS**. See
`CORRECTION_1150.md`.
