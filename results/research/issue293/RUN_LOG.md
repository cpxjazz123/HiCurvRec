# Issue #293 — RUN_LOG

## Freeze (2026-11-29)

* issue: #293 `Stage2/Stage3: per-graphlet-type curvature bias in the Sinkhorn assignment (mixed geometry, 2018)`
* acceptance list (frozen from the issue body):
  * C1 Stage2: the candidate trains 1000 epochs on the 2018 data; the real entry smoke passes; the SID is
    checkpoint-bound (export manifest) and its sha is recorded.
  * C2 identity: with the role geometry off, the candidate's assignment equals the baseline bitwise.
  * C3 accuracy: the grouped closed-form role cost equals `r48k_geometry`'s reference distance ≤ 1e-8.
  * C4 activation: the role values change the cost and the Sinkhorn indices; the cost is finite.
  * C5 table integrity: the role table covers 9,922 items with the frozen κ map and counts.
  * C6 Stage3: `test_R@10` on the 2018 population compared with the paired baseline
    `baseline/TIGER_2018_beh_rq` (**0.1036**); adoption floor per CLAUDE.md §25 (`> 0.065`).
  * C7 SID diagnostics: collision rate and L1/L2/L3 structure per CLAUDE.md §63.
  * C8 evidence: `results/research/issue293/` holds the roles table, candidate source hashes, SID sha,
    Stage2/Stage3 metrics and VERDICT.
* INFRA_MODE = `FROZEN` (the issue has no infra authorization; only the candidate tree and the
  issue's own evidence files change).
* Training: **yes** (Stage2 1000 epochs + the frozen Stage3 protocol); single run, no seeds, 2018 only.

## Modification scope

* candidate tree `stage2_RQ-VAE/TIGER_2018_rgeo_rq` (copy of `baseline/TIGER_2018_beh_rq` + the role
  geometry in `model/layers.py` + the role table wiring in `train_rqvae.py`);
* `results/research/issue293/{build_roles.py, roles_2018.npz, ROLES_2018.json, patch_k293.py, tests/}`.
