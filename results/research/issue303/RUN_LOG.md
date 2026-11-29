# Issue #303 — RUN_LOG

## Freeze (2026-11-29)

* issue: #303 `Stage3: evaluate the frozen 2018 SID from #302 curvature-selected positives`
* body: `results/research/issue303/ISSUE_BODY.md`, sha `81005838a6d2a73d`
* INFRA_MODE = `FROZEN`; Stage3 only; the Stage2 product is reused untouched (no retrain, no SID edit).

## Binding verification (before the launch)

* SID: `results/stage2_RQ-VAE/_runs/stage2_c9e24823fa7e492d9cfe6d2e12600734/TIGER_2018_brM2_rq/result/item_sids.json`
  sha256 **367b0a1e2022e956123e37ce1a4810ccc191ba541b49b2589835ed47f718da0b** — matches the issue's
  required hash.
* `export_manifest.json`: checkpoint sha 6d5c9b35…, same_l1 1.0, same_l3 1.0, differing_items 0,
  rewritten_from_checkpoint true; collision 0.054626 (reported by the gate).
* Protocol: the frozen 2018 Stage3 (150 epochs, seed 42, beam 20, NO_EVAL True, SKIP_TEST False),
  the same data split/decoding/eval as the 2018 benchmark (`ok: true` from the gate).

## Acceptance

* T1 the SID/checkpoint identity as above.
* T2 the Stage3 run completes with `test_final.json` (R@10/R@5/NDCG@10, n_eval 24,772).
* T3 the comparison with the native behaviour baseline (R@10 0.1036, the historical report);
  **M1 has no Stage3 run** — the curvature-increment attribution from M2 vs native alone is marked
  as a gap (the issue's own rule).
* T4 the run id/command/config/checkpoint/SID identity/metrics/logs recorded; the §6b archive
  attempted.

## Result

* Stage3 run `Nov-30-2026_00-36-35`, 150 epochs; `test_final.json`: R@10 **0.080817**, R@5 0.065679,
  NDCG@10 0.058777, n_eval 24,772.
* Native baseline (historical) R@10 0.1036 → Δ −0.0228 (−22.0 %).
* The M1 Stage3 is missing → the curvature-increment attribution is a gap (the issue's rule).
* R2 archive: `r2:genrec/116/`, 39 files; the ledger entry 116 in
  `results/research/issue139/r2_ledger.json`.
