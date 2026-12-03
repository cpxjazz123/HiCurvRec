# Issue #555 closed — CurvAlignDiffRQ is fault-free but misses gate A (−73)

**Verdict: COMPLETED (negative).** The same-manifold geodesic readout migrates the #550
mechanism to the `graphwedge` target without an implementation or archive defect, but it
does not beat the Euclidean `graphwedge` baseline on the same 24,772 test rows:

| run | hits | Recall@10 | Recall@5 |
|---|---:|---:|---:|
| **CurvAlignDiffRQ** | **2,378** | **0.0959954788** | **0.0765380268** |
| #501 `graphwedge` | 2,451 | 0.0989423543 | 0.0791215889 |

**−73 hits (−0.29469 pp)**. Gate A required **≥ 2,481** (+30), so the phase-one gate is
not met and no phase-two migration is authorized. This is a valid negative result, not a
training or export fault.

## Evidence

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_curvalign_rq`, commit `52ecc777aa`;
  `model/`, `graphcoord.py`, `graphwedge.py` byte-identical to #501; new `curvdiff.py`
  and `target_identity.json` sidecar.
- Tests/smoke: 56 tests pass; four-rank gloo smoke
  `DDP_OK ... HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000`.
- Stage2: `stage2_fd0f966353a2434384aaa16d47c0c28a`, four ranks, 1024/rank, global 4096,
  1000 epochs, seed 42. SID `06b21029cecf536f74afe06d37ba6077168249de73de2b905e06cdafd10b76cf`;
  `export differing_items=0`; collision `0.02953034`; occupancy `[255,256,256]`;
  `audit_loss=0.0806784`; `audit_swap_delta=3.574e-05`; `head_max_rank_diff=0.0`.
- SID gate: `allow=true`; diagnostics `quant_error=0.1063749` (above 0.100) and
  `effective_rank=10.4785` (above 8.0) are recorded as warnings.
- Target: `motif_wedge_curvalign_coords.npz`, sha256
  `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`, digest
  `95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868`, coverage
  `0.9990929248`; `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`.
- Stage3: `Dec-03-2026_18-49-33`, four ranks, 150 epochs, seed 42, beam 20, R@5
  `0.0765380`, nDCG@10 `0.0719335`, `rank_mismatches=0`.
- First failures: L1/L2/L3/4th `12,335 / 8,939 / 525 / 595`; conditional L2|L1
  `0.2812575`, L3|L2 `0.8499142`, full|L3 `0.7998655`; `er=17.28316`.
- Paired swaps vs `graphwedge`: 408 candidate-only / 481 reference-only; vs `graphm3`
  489 / 579; vs `graphm4` 516 / 444; vs R2 163 428 / 600; vs R2 123 627 / 815.
- Stage4: `audit_20261203T080123Z.json`, `verdict=PASS`, `archive_ready=true`,
  `issues=[]`; R2 `r2:genrec/248/`, 52 files, ledger key `248`.

## Knowledge increment

The L1 premise was directionally correct: L1 first failures fell by 472 and L3 by 362.
But L2 first failures rose by 974, so the readout-only change lost more than it gained.
H16 (frame rebound is the binding constraint) is **REFUTED**, H17 (readout-only change is
null/negative) is **SUPPORTED**, H18 (frozen c*/s* suffices) is **REFUTED**. The next
mechanism should target the L2 hard-code assignment/partition, not another readout metric.

Full report: `results/research/issue555/VERDICT.md`.
