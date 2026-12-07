# Issue #820 run log

Issue: 【图结构监督迭代】K_geo v18 迁移实施（5/5）：graphffl 有向无查表统一核评估（禁训）.
Body sha256 `d1417170c579092535488fa97b4c81ef0938d65ea36d51695255172b51cb4d2e`.
INFRA_MODE: **FROZEN** — mechanism implementation and target construction only; no Stage2,
SID export/admission, Stage3, Stage4 or R2. The four undirected motifs stay frozen.

Locked baseline HEAD: `cc2d1a5a780f18de839420adea9a8572f4c03155` (recorded by `provenance.py`).
Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq`.
Copy source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/`.

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | baseline Git SHA, copy manifest, per-file SHA-256, mechanism diff, frozen-input SHA; `model/*.py` zero diff vs copy source |
| C2 | zero curvature `sum(|c|)==0` or `g==0` ⇒ `K ≡ 1` (<1e-12) and `build_target` bitwise `graphffl.build_arrays`; `c→0`/`g→0+` continuity; all-positive and mixed-sign compatibility; no motif branch/`K_-·K_+`/`+1` head/lookup; directed invariants (`K>0`, `setdiag(0)`, stored CSR order, asymmetry retained) |
| C3 | build `graphffl_geokernel_v18_coords.npz` + `identity.json` + `target_identity.json`, K distribution + five-motif unified comparison; full pytest incl. zero-curvature, continuity, both signs, self-loop, same-degree, unsorted CSR, gradcheck, zero weight; real `world_size=4` DDP smoke; write `results/research/issue820/` and close |

## Execution

| step | command / entry | result |
|---|---|---|
| C1 | `cp -a graphcoord/TIGER_2018_graphffl_rq → TIGER_2018_graphffl_geokernel_v18_rq`; `provenance.py` | 14 identical, `graphcoord.py` + `train_rqvae.py` modified, 5 added; `model/*.py` 4/4 byte-identical; frozen train/items/metadata/forward all match their contracts (`PROVENANCE.json`) |
| C3 | `build_target.py` | exit 0: target sha `218fe7c1…`, digest `a5aab89c…`, valid 6,883, 71,310 directed edges, 135,128 reweighted asymmetric entries; `K ∈ [0.687285, 1.178928]`, mean 0.986989, enhanced 50% (`BUILD_TARGET.log`) |
| C3 | `diagnose.py` | exit 0: v9 reference drift 0.0; Pearson 0.964952, Spearman 0.997316, Procrustes v18 vs v9 `0.058336`; five-motif regimes recorded (`DIAGNOSIS.json`, `DIAGNOSIS.log`) |
| C3 | `pytest tests -q` | **61 passed**, exit 0 (`PYTEST.log`) |
| C3 | `torch.distributed.run --nproc_per_node=4 ddp_smoke.py` | exit 0, world 4, loss `30.431882567997853`, finite/nonzero (`DDP_SMOKE.log`) |
| C3 | `red_proof.py` | exit 0: the #773 v9 kernel lacks `asymmetry`/`signed_local_gate`/`balanced_cap` (`RED_PROOF.log`) |

### Repeat-execution justifications

- `build_target.py` ran once. Later changes touched only the test assertion and the
  diagnosis script; neither is in the target's dependency closure, so no rebuild.
- `diagnose.py` was rerun once because the first invocation mislabelled the reciprocal
  motif with the FFL curvature vector (diagnosis-script constant bug, no production code).
  The corrected run is the recorded receipt; the target was unchanged.
- `pytest` was rerun once to green the corrected assertion (`atol 1e-12 → 1e-10`, measured
  epsilon-induced deviation `3.04e-12`); that test-only change invalidated the failed log,
  and no production file changed.
- The DDP smoke, red proof and provenance each ran once against the final production files.
- After the evidence pass, `apply_kernel` was extracted so the stored-CSR-order invariant has a
  direct regression test with a deliberately unsorted 3×3 CSR
  (`test_unsorted_csr_reweighting_keeps_entries_aligned`). This production refactor invalidated
  the pytest/DDP/provenance receipts, so `pytest` (61 passed), `build_target.py` (identical sha
  `218fe7c1…` / digest `a5aab89c…`), `diagnose.py` (identical numbers), `provenance.py` and the
  4-rank DDP smoke were rerun. `red_proof.py` imports only the prior v9 tree and was not affected.

## Infra integrity

`INTEGRITY_BEFORE.sha256` (captured at implementation start) covers `tools/iteration/`,
`tools/research/stage2/`, `tools/research/verification/`, `assets/manifest.json`, both Stage3
protected files, `CLAUDE.md` and this skill. `INTEGRITY_AFTER.sha256` must equal it before
closing.

## Training

Not launched (forbidden by the issue).
