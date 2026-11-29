# Issue #303 — VERDICT

## Binding and protocol

* SID: `results/stage2_RQ-VAE/_runs/stage2_c9e24823fa7e492d9cfe6d2e12600734/TIGER_2018_brM2_rq/result/item_sids.json`,
  sha256 **367b0a1e2022e956123e37ce1a4810ccc191ba541b49b2589835ed47f718da0b** — the required hash.
* `export_manifest.json`: checkpoint sha 6d5c9b35…, same_l1 1.0, same_l3 1.0, differing_items 0,
  rewritten_from_checkpoint true; the gate reported collision 0.054626 (< 0.4), quant error 0.0376
  (band 0.035–0.100), effective rank 6.16.
* The frozen 2018 Stage3 protocol verified by `stage3_start` (150 epochs, seed 42, beam 20,
  NO_EVAL True, SKIP_TEST False); the run `Nov-30-2026_00-36-35`, 150 completed epochs.

## Result (the same-checkpoint SID, the 2018 population, n_eval 24,772)

| arm | R@10 | R@5 | NDCG@10 |
|---|---|---|---|
| native behaviour baseline (historical) | **0.1036** | 0.0827 | 0.0766 |
| **M2 curvature-selected missed positives** | **0.0808** | 0.0657 | 0.0588 |
| Δ | **−0.0228 (−22.0 %)** | −0.0170 | −0.0178 |

## Attribution gap (the issue's own rule)

M1 (the co-occurrence-selected missed positives) has **no Stage3 run**; the M2-vs-native comparison
therefore cannot attribute the −22 % to the curvature selection alone (the whole missed-positive
branch may be responsible). The M1 Stage3 is recorded as **missing**.

## Background from #302

* The edge-level diagnostic remains positive: the curvature order repairs 3.316 % vs 2.955 % of the
  frozen-B missed edges (training) and 3.170 % vs 2.716 % (independent validation).
* The SID-level metrics: M1 P 0.154327 / N 0.007420 / C 0.050191; M2 0.152793 / 0.007170 / 0.054626.

## Archive

The §6b R2 archive completed: `r2:genrec/116/` (39 files; the Stage2 source tree, item_sids.json,
rqvae_best.pth, the recall records), the per-file hashes in `results/research/issue139/r2_ledger.json`
(entry 116).

## Verdict

The Stage3 downstream is **negative**: R@10 0.0808 vs the native 0.1036 (−22.0 %), R@5 and NDCG@10
fall in the same proportion. The missed-positive branch's edge-level repair advantage (a #302
diagnostic) does **not** translate into downstream recommendation quality, and the curvature-selection
attribution remains open because the M1 Stage3 is missing. The behaviour baseline (0.1036) remains
the frontier.

## Status

T1–T4: the binding PASS, the protocol PASS, the comparison recorded, the archive PASS; the M1 gap
recorded. Closed as a **negative downstream result** with the attribution gap documented.
