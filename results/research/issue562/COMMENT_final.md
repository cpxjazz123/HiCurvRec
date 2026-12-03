# Issue #562 closed — CurvQuantRQ is fault-free but the SID gate rejects the Stage2 export

**Verdict: COMPLETED (negative, stopped at the mandatory SID gate).** The endogenous
four-block curvature quantizer trained for the full 1000 epochs without NaN or DDP faults,
but the representation collapsed and the existing gate refused the SID:

| check | value |
|---|---|
| Stage2 run | `stage2_85da1fe687844fdfb4c712ff35b828c4`, 4 ranks, 1000 epochs |
| SID SHA256 | `ebc4495e8f2797e3dae61bc7be7bd2e9992ee0e03a678b9a3d42bb083fff9218` |
| three-level collision | **0.96049184** (limit 0.40) -> `allow=false` |
| L1/L2/L3 unique | `1 / 35 / 102` |
| raw unique | `389 / 9,922` |
| final alpha | `[1.29761,1.35472,1.30583,1.31523]` |
| final curvatures | `[0.68889,0.70013,0.69057,0.69248]` |
| alpha max rank diff | `0.0` |
| quant_error / effective_rank | `NOT_AVAILABLE` — the gate stopped before vector measurement |

No Stage3, Stage4, or R2 archive was produced: the issue explicitly says a rejected SID
gate must stop the chain, and `waive_collision` was not used.

## Evidence

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_curvquant_rq`, commit `e23aea8577`;
  `graphcoord.py` and `graphwedge.py` byte-identical to #501.
- 41 tests pass, including zero-curvature equivalence, geodesic distance identities,
  curvature-parameter gradients and the baseline mutation tests.
- Four-rank smoke:
  `DDP_OK ... ALPHA_MOVED=True alpha_max_rank_diff=0.000000000000`.
- Stage2 audit: `audit_loss=0.26219386`, `audit_swap_delta=4.70877e-05`,
  `export differing_items=0`, final L1/L2/L3 occupancy `1/35/102`.
- SID gate evidence: `results/research/issue562/sid_quality.json` (`allow=false`).

## Knowledge increment

Moving curvature into the quantizer is not automatically stable: alpha evolved past 1.0
(`c*≈0.69`) and the L1 codebook collapsed to one code. H26 is **REFUTED**; H25 and H27 are
**INCONCLUSIVE** because no Stage3 L2 measurement is allowed after the gate rejection. The
next mechanism must first regularize the curvature-driven code assignment or bound the
curvature state before it can test the L2 hypothesis.

Full report: `results/research/issue562/VERDICT.md`.
