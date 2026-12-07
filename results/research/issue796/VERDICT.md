# Issue #796 verdict — K_geo v13 on graphm3, implementation complete, training explicitly not run

**INFRA_MODE = FROZEN.** No mechanism in any other tree, no `model/*.py`, no frozen protocol change.
No Stage2 training, SID export/admission, Stage3, Stage4 or R2 upload.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | diagnosis v13 vs v12/v11 (m3) and v11 (wedge): kernel min/q25/q50/q75/max/mean/std, rank-32 SVD spectrum, effective rank, Procrustes; wedge `< 0.05`; m3 not flat | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `DIAGNOSIS.log` | **PASS** |
| C2 | baseline git SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff, frozen input SHA, sidecar keys `path`/`sha256`/`content_digest` | `PROVENANCE.json`, `PROVENANCE.log`, `target_identity.json` | **PASS** |
| C3 | target + identity + sidecar; full pytest; real `world_size=4` DDP smoke | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log` (59 passed), `DDP_SMOKE.log` (`DDP_OK world=4`) | **PASS** |
| C4 | no training and evidence under `results/research/issue796/` | this directory; no `_runs`, no SID, no Stage3 logs | **PASS** |

## Key numbers

| metric | v11 m3 | v12 m3 | **v13 m3** |
|---|---|---|---|
| kernel min | 0.4837 | 0.8552 | **0.6975** |
| kernel q25 | 0.8395 | 0.9078 | **0.9012** |
| kernel q50 | 0.9117 | 0.9854 | **0.9909** |
| kernel q75 | 0.9632 | 1.0758 | **1.0670** |
| kernel max | 1.0717 | 1.1239 | **1.1653** |
| kernel mean | 0.8914 | 0.9908 | **0.9812** |
| kernel std | 0.0986 | 0.0834 | **0.0980** |
| effective rank (rank-32) | — | 31.2538 | **31.3426** |

- `alpha = 1` (graphwedge) is unchanged: kernel field max abs difference `2.15e-13`, Procrustes against
  the v11 target `2.24e-10 < 0.05`.
- graphm3 target Procrustes onto v12 `0.14075 > 0.05`: the target is materially new (digest
  `48e43734…` vs v12 `a0955d49…`), so this is a mechanism change, not a rerun.
- Robust scale `(q75−q25)/1.349 = 1.73196`; amplitude bound `g_wedge/g = 2.51733` (`g = 0.16092`,
  `g_wedge = 0.405094`). Both derived from frozen `issue572` values.

## Verdict

`COMPLETED` as a Part-1 implementation issue: diagnosis registered, v13 implemented from the mandated
copy source, target built and hash-bound, 59/59 tests pass, four-rank DDP smoke passes, wedge fidelity
holds to machine precision, and the graphm3 kernel is no longer a near-flat field. `H4` (recall effect)
remains `OPEN` by design — the issue forbids training, so the Stage2/3/4 decision belongs to the next
authorised run issue.
