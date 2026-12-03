# Issue #558 closed — IsoGeoAlignRQ is fault-free but misses gate A (−134)

**Verdict: COMPLETED (negative).** Block-RMS locking removed the #555 rank explosion and
pulled quantisation into the admission band, but it did not recover L2 or the baseline on
the same 24,772 test rows:

| run | hits | Recall@10 | Recall@5 |
|---|---:|---:|---:|
| **IsoGeoAlignRQ** | **2,317** | **0.0935330212** | **0.0748021960** |
| #501 `graphwedge` | 2,451 | 0.0989423543 | 0.0791215889 |
| #555 `CurvAlignDiffRQ` | 2,378 | 0.0959954788 | 0.0765380268 |

**−134 hits (−0.54093 pp) vs `graphwedge`**. Gate A required **≥ 2,481** hits; no
phase-one migration is authorized. Stage4 is `PASS` / `archive_ready=true` /
`issues=[]`, and the six-piece run is archived at `r2:genrec/249/`.

## Evidence

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_isogeoalign_rq`, commit `a90a19e8ad`;
  `model/`, `graphcoord.py`, `graphwedge.py` byte-identical to #501; new `curvdiff.py`,
  `target_identity.json`, and `iso_geodesic_coordinate_loss`.
- 57 tests pass; four-rank gloo smoke
  `DDP_OK ... HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000`.
- Stage2 `stage2_5199592fe6694d4c87067f6f295aed34`: four ranks, 1024/rank, global 4096,
  1000 epochs, seed 42. SID `d720102b139a47155c8223cb9329972a9eed33c3b60a019bbc1a03d1401b1fae`;
  `export differing_items=0`; collision `0.04364040`; occupancy `[252,251,256]`;
  `quant_error=0.09455634`, `effective_rank=3.07402` (both inside the diagnostic band);
  `audit_loss=0.09473132`, `audit_swap_delta=3.68580e-05`, `head_max_rank_diff=0.0`.
- SID gate: `allow=true`, no warnings.
- Target: `motif_wedge_isogeoalign_coords.npz`, sha256
  `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`, digest
  `95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868`, coverage
  `0.9990929248`; `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`.
- Stage3 `Dec-03-2026_19-31-57`: four ranks, 150 epochs, seed 42, beam 20, R@5
  `0.07480220`, nDCG@10 `0.06939637`, `rank_mismatches=0`.
- First failures: L1/L2/L3/4th `12,044 / 9,140 / 598 / 673`; conditional L2|L1
  `0.2818982`, L3|L2 `0.8333333`, full|L3 `0.7749164`; `er=15.47908`.
- Paired swaps vs `graphwedge`: 421 candidate-only / 555 reference-only; vs #555
  `411 / 472`; vs `graphm3` `419 / 570`; vs `graphm4` `485 / 474`; vs R2 163 `365 / 598`;
  vs R2 123 `611 / 860`.
- Stage4: `audit_20261203T084158Z.json`, `verdict=PASS`, `archive_ready=true`,
  `issues=[]`; R2 `r2:genrec/249/`, 52 files, ledger key `249`.

## Knowledge increment

The radial lock worked on the rank symptom (`effective_rank` 10.48 → 3.07) and improved
L1 to 12,044 first failures, but L2 absorbed the gain (9,140, worse than both graphwedge
and #555). H20 is **REFUTED**; H21 is **SUPPORTED**: with healthy quantisation and rank,
the residual failure is on the L2 hard-code partition, not the readout scale. H19 is
**INCONCLUSIVE** because the radial channel explains the rank blow-up but not the L2
regression. The next mechanism should target L2 assignment/codebook geometry.

Full report: `results/research/issue558/VERDICT.md`.
