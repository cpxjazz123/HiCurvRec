## Issue #1149 completed - `INERT_READOUT` (evidence-chain repair PASS; no training)

All v60b evidence-chain fixes are implemented and reproducible:

- `shape_mode`/`offline_precheck` interface fixed; clean run has no
  `KeyError: 'delta'`.
- `model/*.py` 4/4 byte-identical to
  `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model/`.
- Frozen L1 equals authoritative Phase-1 SID `221404d6...`: **0/9,922
  mismatches**.
- Real `optimizer.step()` test: L1 tokens and L1 codebook unchanged.
- Half-split utilities (`half_split_components`, `permuted_u`) and trainer arm
  selection are wired; no training is run.
- Evidence hashes and test counts are recomputed: **12 passed**.

Offline precheck result: signed rho **0.050931**, beta-zero **220/235 =
93.617%**, Delta max **0.831233**, P0 error **8.77e-10**; item activation
**76.998% of valid / 15.924% of all**; clip tie fraction **0.099217**.

The readout-absorbability gate fails:
`1 - ||Delta - W*r|| / ||Delta|| = **0.096767 < 0.10**`. Per the contract this
is **`INERT_READOUT`**: no training, no tuning, no Stage3 reranking. This is a
valid negative mechanism result.

Evidence: `results/research/issue1149/` and the candidate tree.
