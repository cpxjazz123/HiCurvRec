# Issue #777 run log — graphwedge K_geo v9 implementation (no training)

- Issue: #777 — K_geo v9 five-motif isomorphism (1/5), graphwedge
- Body sha256: `c80a1683c276af906bd3a87142e5562068ff19715fe0b6a10ccfda8f2c2f662a` (saved copy)
- INFRA_MODE: **FROZEN** (issue is implementation + tests only; no training)
- Start HEAD: recorded in `PROVENANCE.json` (`baseline_sha`)

## Training decision (issue text → action)

The issue states 严禁启动 Stage2、SID 导出/准入、Stage3 或 Stage4; acceptance is code,
math invariants, unit tests and a `world_size=4` DDP smoke. No training was started.

## Work sequence

1. Copied `graphcoord/TIGER_2018_graphwedge_rq` → `TIGER_2018_graphwedge_geokernel_v9_rq`
   (excluding caches), keeping `model/*.py` byte-identical.
2. Replaced `graphcoord.py` with the canonicalising stable-SVD version (same file as the
   v5/v9 kernel trees), added `zero_diag.py` (#751) and `curvdiff_mixed.py` (#770) with the
   motif import switched from `graphrecip` to `graphwedge`.
3. Added `geokernel_v9_wedge.py`: v9 analytic formula, wedge calibration (#572), strict
   zero-curvature branch → `graphwedge.build_arrays`, kernel-weighted symmetrised adjacency
   with explicit diagonal removal, target built through `zero_diag.build_arrays`.
4. Wired `train_rqvae.py`: arm identity, `geokernel_v9_wedge` target/identity, mechanism
   metadata. No training launched.
5. Wrote tests first: kernel invariants + stable SVD + copied source suite; ran before the
   target existed (red on the hash-bound target test), then built the target and re-ran.

## Acceptance checklist

| id | requirement | status |
|---|---|---|
| C1 | copy manifest, baseline SHA, per-file SHA, model zero diff, canonical sidecar | covered by `PROVENANCE.json` + `target_identity.json` |
| C2a | zero curvature `K≡1` + bit-identical `GW.build_arrays` | unit test |
| C2b | curvature/gain only from #572 wedge calibration | `load_calibration`, target identity |
| C2c | `K>0`, finite, bounded, zero diagonal, crossing-zero continuity | unit tests |
| C3 | full unit suite + 4-rank DDP smoke | pytest + DDP log |
| C4 | no Stage2/3/4 | no run artifacts created |

## Forbidden operations (issue text)

Stage2 (1000 epochs), SID export/admission, Stage3 (T5 150 epochs), Stage4: **not run**.

## Results

- Red before target build: `test_real_target_active_and_hash_bound` failed with
  `FileNotFoundError` on `graphwedge_geokernel_v9_identity.json` (8 passed, 1 failed).
- Target built: sha256 `7468a2ea547174cdfffa2ed5a07006f41a11bcd1707c34c1bec631f42387a3a2`,
  content digest `d146d154…`, 9,913 valid, kernel `[0.6674494, 1.4158657]`, mean `0.9838327`,
  enhanced `42.5973%` / damped `57.4027%`.
- Full unit suite: **47 passed in 76.66s** (`PYTEST.log`, sha256 `73f7a80d…`).
- 4-rank smoke: **`DDP_OK world=4 loss=1.63077152 coord=0.00829349`**
  (`DDP_SMOKE.log`, sha256 `fcb8afaa…`).
- No Stage2/SID/Stage3/Stage4 artifact exists for this arm.
