# Issue #553 run log — CurvDiffM4RQ (phase-two migration 2/3)

## Mode
`FROZEN`: the issue authorizes the candidate mechanism and its dedicated tests only.
Baseline `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` is read-only; public infra,
`tools/iteration/`, Stage3 entry and assets are untouched.

## Acceptance checklist (issue text)
- C1 provenance: copy baseline, record Git SHA, per-file hashes, zero-hand-change diff vs
  #550 `curvdiff.py`, frozen input SHA.
- C2 purity: `graphcoord.py`, `graphcoord_reference.py`, `graphm4.py`,
  `graphm4_reference.py`, `model/` byte-identical to #495; add `curvdiff.py` and
  `target_identity.json`; bind target in `train_rqvae.py`.
- C3 tests: gradcheck all branches `<1e-5`, C1 continuity, zero-curvature degradation,
  geometry identities, isotropic scaling, synthetic tree/sphere, same-degree control,
  gradient path, zero-weight equivalence.
- C4 real graphm4 build, coverage `0.983169`, three-way raw/isotropic audit; record `c*`
  and compare with #550 / #551.
- C5 mutations + four-rank gloo smoke.
- C6 Stage2 four-card DDP, global batch 4096, 1000 epochs, seed 42; SID SHA and all layer
  metrics.
- C7 SID gate.
- C8 Stage3 four-card 150 epochs, seed 42, beam 20, same-run trace.
- C9 Stage4 PASS + R2 archive + ledger.
- C10 report and close with paired L1/L2/L3/4th decomposition and three-motif curvature
  comparison.

## Status
- [x] read issue, FROZEN mode, root-cause diagnosis and six questions
- [ ] copy baseline + provenance
- [ ] target build + tests + smoke
- [ ] Stage2
- [ ] Stage3
- [ ] Stage4 / R2
- [ ] report / close

## Infra checkpoint (start)
Pending first snapshot.

## Target build (2026-12-03 18:02–18:05)
- Interpreter: `genrec_env/bin/python3.10` (the issue #495 build interpreter). The
  Stage2 interpreter 3.9 computes a 9,754-node graphm4 motif as a SciPy-version
  artifact; 3.10 reproduces the frozen #495 coverage exactly.
- Output `results/research/issue553/motif_m4_curvdiff_coords.npz`
  sha256 `b04467a7f294c618e5d76d05da7bec3ef349884d3ad179d29b8667af73df27bd`,
  content digest `5701071e720d143e24a47fa31bf7f392fd13523967324cfdaf64df191ea101d6`.
- valid 9,755 / masked 167 / coverage `0.9831687159846805` (issue target 98.3169%).
- `c* = [0.0604450, 0.3088016, 0.0694312, 0.5151097]`; max `0.5151097`.
- Gate: raw adaptive beats `c=0`; isotropic adaptive does not (`beats_c0_iso=false`).
  This is the same qualitative target-level failure as #551, so H13's isotropic
  prediction is already weakened; Stage3 remains the formal decision.

## Provenance and tests
- `PROVENANCE.json`: baseline `graphcoord/TIGER_2018_graphm4_rq` commit
  `1165c4ed228d826da81ecc8342480479afaafecd`; added `curvdiff.py`,
  `curvdiff_reference.py`, `target_identity.json`, two tests; only `train_rqvae.py`
  changed among baseline files; `curvdiff.py` differs from #550 in exactly 9 lines.
- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphm4_curvdiff_rq/tests -q`:
  **54 passed** (`tests_r1.log`).
- Four-rank gloo smoke: `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  (`ddp_smoke.log`).

## Stage2 (2026-12-03 18:08–18:09)
- `stage2_start` dispatch `stage2_a6625d9d8e24424eaefe235861f57dab`; smoke PASS
  (entry collision 0.090002; behavior graph NOT_APPLICABLE); four ranks at
  0/1/2/3, effective global batch 4096, 1000 epochs, seed 42, exit 0.
- Final: `collision=0.04162467244507151`, raw unique 9,509 / 9,922,
  coverage `0.9831687159846805`; L1/L2/L3 unique 247/256/256, max buckets
  111/276/107; `audit_loss=0.09117365628480911`,
  `audit_swap_delta=5.079805850982666e-05`, head
  `c19b9ac2ab364993d8480a93fae07c4ae749a029fc08a6a2df9f88d01136e07b`,
  checkpoint `77f353dfb42c02d56e2d217a2ed717208264080a1ff72c30ff5072bbc80a9cf0`.
- SID `item_sids.json` sha256
  `412fdb16f3bc1651506ad5169d4c1a1ed0c5b7c7452b32029ba1f75abd10e29d`;
  `export_manifest.json` reports `differing_items=0`, `same_l1=1.0`, `same_l3=1.0`.
- Layer record
  `results/stage2_RQ-VAE/TIGER_2018_graphm4_curvdiff_rq/stage2_metrics/412fdb16...json`:
  `l3_collision=0.04162467`, `l3_refinement_gain_bits=0.9031368`,
  occupancy `[247,256,256]`, `l1_hard_er=13.577299`, `l1_positive_hit_rate=0.0782335`,
  `l1_negative_hit_probability=0.00576208`.

## Stage3 (2026-12-03 18:10:57 start)
- `stage3_start`: pid `1513837`, variant `TIGER_2018_graphm4_curvdiff_rq`, four cards,
  SID quality allow; collision `0.0416`, quant_error `0.0797389`, effective_rank
  `7.94847`; protocol 150 epochs / seed 42 / beam 20 / no early stop.
- Layer-record path fixed to the canonical Stage2 tree after launch; Stage3 continues
  from the already frozen SID/checkpoint snapshot.
