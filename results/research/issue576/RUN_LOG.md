# Issue #576 run log

## Mode

`FROZEN`: the issue authorizes a candidate mechanism and its dedicated tests, not
public infrastructure.  Candidates are file-for-file copies of
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` and
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; only mechanism modules,
target wiring, arm name and dedicated tests changed.

## Diagnosis (before implementation)

- `diagnosis_spectrum.json`: graphm3 has 2,074 components (2,070 isolated,
  3 × 3-node, 1 × 7,843-node).  Plain top-4 `1.500000, 1.500000, 1.500000,
  1.497541`; deflated top-4 `1.351403, 1.333120, 1.298026, 1.274953`.
  Orthogonality `6.22e-17`.
- `diagnosis_spectrum_wedge.json`: graphwedge has 10 components (9 isolated,
  1 × 9,913).  Plain top-4 `1.477374, 0.797451, 0.767522, 0.720651`; deflated
  top-4 `0.796539, 0.766340, 0.719565, 0.640672`.
- The issue's "32 × 1.5" count is not observed; only four leading modes are
  stationary/near-stationary.  The `#488` target is a different SciPy result
  (see `DIAGNOSIS.md`), so gate B cannot be read as a pure geometry test.

## Targets

| target | sha256 | valid | components | stationary modes |
|---|---|---:|---:|---:|
| `graphwedge_deflatedricci_coords.npz` | `0eca1edb…` | 9,913 | 10 | 1 |
| `graphm3_deflatedricci_coords.npz` | `ce4fd4fe…` | 7,852 | 2,074 | 4 |

Target builders: `results/research/issue576/build_targets.py`;
logs: `build_targets.log`; identities: `graphwedge_target_identity.json`,
`graphm3_target_identity.json`; provenance: `PROVENANCE.json`.

## Tests

- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphm3_deflatedricci_rq/tests -q`
  -> **54 passed** in 139.11s.
- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphwedge_deflatedricci_rq/tests -q`
  -> **48 passed** in 139.11s.
- Four-rank gloo smoke:
  - m3: `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  - wedge: `DDP_OK world=4 loss=1.63077152 coord=0.00829349` (rerun on port
    29511 after a local port collision with the parallel m3 smoke; no code
    change).
- The synthetic 40-triangle test uses the true `1.25` trivial eigenvalue of the
  baseline `setdiag(0)` operator, not the issue's mathematically impossible
  `1.5`; the projector nullspace and orthogonality assertions pass.

## Stage2 — graphwedge

- Run id `stage2_76bad317dff74179930724b16e8a149c`.
- Source `.../src`; four ranks, 1024/rank, global 4096, 1000 epochs, seed 42.
- Completion: `exit_code=0`, 1000 epochs, 48.2s; collision
  `0.03668615198548675`; L1/L2/L3 unique `249/256/256`.
- SID: `.../result/item_sids.json`,
  sha `d5d30596b045d30c18679bf6ac48f10d7a1ab5845008bd1a90b2dbf2cee904fe`.
- Stage2 metrics record: `d5d30596...json` (`allow=true`, quant_error
  `0.1334978737`, effective_rank `12.1146216683`, `l1_hard_er`
  `17.8870515798`).

## Stage3 — graphwedge

- Started `2026-12-04T03:37:37` (UTC+11), pid `992835`, four-rank T5, 150 epochs,
  seed 42, beam 20.
- Run `Dec-04-2026_03-42-54`; test: **2,531 hits**, Recall@10
  `0.10217180687873405`, Recall@5 `0.08097852414015824`.
- Gate A: **PASS** (2,531 ≥ 2,481; +50 over the line; +80 vs #501, +42 vs
  #574, −42 vs #572).
- Analysis: `stage3_analysis.json`; Stage4 `PASS`
  (`audit_20261203T165528Z`); R2 `r2:genrec/267/`.
- Stage2 metrics record was completed with `graph_target` after the first
  Stage4 metadata check; no retraining was triggered.

## Stage2 — graphm3

- Started after gate A: run id `stage2_8b30be54c3a44b369928b789ea785841`,
  arm `TIGER_2018_graphm3_deflatedricci_rq`.
- Completion: `exit_code=0`, 1000 epochs, 50.9s; collision
  `0.08849022374521265`; L1/L2/L3 unique `234/256/256`.
- SID: `.../result/item_sids.json`,
  sha `2bd6816a7052555507729ae015b2b8e08d234b5c51a7893ab6a84f3b7e948211`.
- Stage2 metrics: `allow=true`, quant_error `0.0559887578`, effective_rank
  `4.0042557019`, `l1_hard_er` `10.8241558725`.
- Stage3 started `2026-12-04T04:05:25` (UTC+11), pid `1352686`, four-rank T5,
  150 epochs, seed 42, beam 20.
- Run `Dec-04-2026_03-59-59`; test: **2,367 hits**, Recall@10
  `0.09555142903277894`, Recall@5 `0.07750686258679154`.
- Gate B: **FAIL** (2,367 < 2,468, −101); +80 vs #572, +82 vs #574.
- Analysis: `stage3_analysis_m3.json`; Stage4 `PASS`
  (`audit_20261203T170824Z`); R2 `r2:genrec/268/`.

## Final state

- Gate A: **PASS** (2,531 ≥ 2,481).
- Gate B: **FAIL** (2,367 < 2,468).
- Both candidates `Stage4 = PASS`, `archive_ready = true`, `issues = []`.
- No retry, seed, ablation, or reference retraining.



