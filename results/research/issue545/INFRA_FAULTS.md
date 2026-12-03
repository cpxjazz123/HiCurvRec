# Issue #545 infra faults

## F1 — Stage4 target identity cannot represent a target built outside `graphcoord.py`
- Command: `stage4_audit variant=TIGER_2018_graphm3_curvdiff_rq
  generation=Dec-03-2026_16-02-25`
- Result: `verdict=FAIL`, `archive_ready=false`, one issue:
  `stage2_target_identity FAIL`; expected the #488 identity
  (`path=results/research/issue488/motif_tri_coords.npz`,
  `sha256=25cc820c…`, `content_digest=48869ef8…`,
  `rule_id=curvature_gain.triangle_motif_spectral.v1`) read from
  `stage2_RQ-VAE/<arm>/graphcoord.py`; actual the #545 identity persisted in the Stage2 metrics
  (`path=results/research/issue545/motif_tri_curvdiff_coords.npz`,
  `sha256=d9d4183b…`, `content_digest=cc57aabf…`,
  `rule_id=genrec.issue545.motif_tri_curvdiff/1`).
- Cause: `tools/stage4/target_identity.py::declared_target` hardcodes
  `stage2_RQ-VAE/<arm>/graphcoord.py` and parses literal `TARGET_*` assignments. Issue #545
  requires `graphcoord.py` to stay byte-identical to #488 and puts the new target in
  `curvdiff.py`; there is no override, registry or second-module path.
- Impact: C9 cannot pass; `results/research/issue139/upload_stage3.py::check_stage2_target`
  calls the same resolver and refuses the R2 archive. The scientific Stage3 result is unaffected.
- Attempted existing interfaces: `stage4_audit` (this failure); R2 upload `check_stage2_target`
  (same failure, no upload attempted because the dry-run prerequisite fails).
- Why not align the metrics with the tree: the audit reads the tree's original #488 declaration;
  writing that identity into the #545 metrics would misstate the actual target and is not allowed.
- Minimal options:
  - A. Infra fix (BUILD, separate issue): let `declared_target` read an optional per-candidate
    identity record (e.g. `stage2_RQ-VAE/<arm>/target_identity.json`) or accept a
    `TARGET_*` declaration from the mechanism module named by the tree; audit and upload then
    compare the persisted metrics with that declaration.
  - B. Owner waiver for #545: accept the persisted curvdiff identity and run Stage4/R2 with the
    target-identity check skipped.
  - C. Owner authorizes modifying `stage4/target_identity.py` + `upload_stage3.py` in this round
    (BUILD) and records the change.

## Status
Issue #545 remains **OPEN / INFRA_BLOCKED** at the packaging step. Stage2, Stage3, analysis and
all mechanism evidence are complete; only the public target-identity contract blocks C9/R2.
