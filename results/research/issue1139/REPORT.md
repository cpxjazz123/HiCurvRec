# Issue #1139 report - v58 evidence and audit receipt correction

## Scope

Evidence-chain correction only. No mechanism math, constants, graph, target, or
training path was changed. No Stage2/SID/Stage3/Stage4/R2/training was run.

## Defects fixed

1. **Clean-checkout tests no longer crash.** `tests/test_formanorth.py` now has
   a module-level host-asset guard. If either base input is missing, the target
   tests `pytest.skip` with the exact filenames:
   `assets/behavior_graph_2018/forward.npz`,
   `results/research/issue956/graphrecip_k64_base_coords.npz`.
2. **Audit receipt corrected.** `AUDIT.md` now classifies E1 as
   `NOT SATISFIED / HOST-LOCAL` and retracts the earlier `E1 PASS`.
   `WHITEBOX.md` no longer claims the target is independent of host assets.
3. **Portable command.** The documented clean command is now:
   `python3 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v58_formanorth_rq/tests -q`
   (run inside the host environment); no `/home/...` or `/fs04/...` path.
4. **Disclosure.** `TARGET_IDENTITY.json` now records `host_inputs` (path + SHA),
   `host_local=true`, `git_reproducible=false`, `moved_threshold=1e-8`,
   `mean_displacement_norm=0.0229434`, `beta_zero_components=218`, and
   `beta_degree_component_spearman=0.681123`.

## Evidence

| check | result |
|---|---|
| host target tests | 12 passed |
| host full tree | 76 passed |
| clean worktree target tests | 12 skipped, reason includes both missing files |
| target SHA | `e49da2f50b9d...` unchanged |
| target digest | `6b9dea94000f...` unchanged |
| model parity | 4/4 |
| math changed | none |
| training | not run |

The clean worktree test log is
`results/research/issue1139/clean_checkout_pytest_rs.log`; a committed text
equivalent is `CLEAN_CHECKOUT_SKIP.txt`. Independent audit receipt:
`results/research/issue1139/AUDIT_1139.md` (PASS).
