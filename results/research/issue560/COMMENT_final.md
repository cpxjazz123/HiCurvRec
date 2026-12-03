# Issue #560 closed — HierCurvPrefixRQ is fault-free but misses gate A (−209)

**Verdict: COMPLETED (negative).** Explicit `s1/s2/s3` prefix supervision changed the
middle-prefix path, but it did not recover L2 or the baseline on the same 24,772 rows:

| run | hits | Recall@10 | Recall@5 |
|---|---:|---:|---:|
| **HierCurvPrefixRQ** | **2,242** | **0.0905054093** | **0.0726626837** |
| #501 `graphwedge` | 2,451 | 0.0989423543 | 0.0791215889 |
| #558 `IsoGeoAlignRQ` | 2,317 | 0.0935330212 | 0.0748021960 |
| #555 `CurvAlignDiffRQ` | 2,378 | 0.0959954788 | 0.0765380268 |

**−209 hits (−0.84369 pp) vs `graphwedge`**; gate A required **≥ 2,481**, so no phase-one
migration is authorized. Stage4 is `PASS` / `archive_ready=true` / `issues=[]`, and the
six-piece run is archived at `r2:genrec/251/`.

## Evidence

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_hiercurv_rq`, commit `5d1502e623`;
  `graphcoord.py` and `graphwedge.py` byte-identical to #501. `model/` now exposes the
  cumulative prefixes; `curvdiff.iso_geodesic_prefix_loss` uses fixed
  `pi=(0.15,0.35,0.50)` with `s3 == quantized`.
- 62 tests pass; four-rank gloo smoke
  `DDP_OK ... HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000`.
- Stage2 `stage2_8efd88fc7ed84d4ab29c7802cafa7624`: four ranks, 1024/rank, global 4096,
  1000 epochs, seed 42. SID `2652a66bd2282e94f2628d90fa6a1fea84c9b8fd10f2b3c44a9778c79f73a325`;
  `export differing_items=0`; collision `0.02892562`; occupancy `[255,255,256]`;
  `quant_error=0.1216214`, `effective_rank=3.5148`; `audit_loss=0.0943340`;
  `audit_swap_delta=3.3632e-05`; `head_max_rank_diff=0.0`.
- Prefix audit losses `s1/s2/s3 = 0.1029762 / 0.0944446 / 0.0916638`; prefix swap deltas
  `3.4668e-05 / 3.3408e-05 / 3.3476e-05`.
- SID gate: `allow=true`, collision `0.02882483`; quantisation warning `0.1216`.
- Target: `motif_wedge_hiercurv_coords.npz`, sha256
  `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`, digest
  `95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868`, coverage
  `0.9990929248`; `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`.
- Stage3 `Dec-03-2026_20-13-09`: four ranks, 150 epochs, seed 42, beam 20, R@5
  `0.07266268`, nDCG@10 `0.06799171`, `rank_mismatches=0`.
- First failures: L1/L2/L3/4th `12,285 / 9,031 / 512 / 702`; conditional L2|L1
  `0.2767678`, L3|L2 `0.8518519`, full|L3 `0.7615489`; `er=14.46724`.
- Paired swaps vs `graphwedge`: 358 candidate-only / 567 reference-only; vs #558
  `372 / 447`; vs #555 `373 / 509`; vs `graphm3` `379 / 605`; vs `graphm4` `423 / 487`;
  vs R2 163 `358 / 666`; vs R2 123 `578 / 902`.
- Stage4: `audit_20261203T092218Z.json`, `verdict=PASS`, `archive_ready=true`,
  `issues=[]`; R2 `r2:genrec/251/`, 53 files, ledger key `251`.

## Knowledge increment

Prefix supervision is active (nonzero prefix audit losses and swap deltas), and L2 first
failures improved slightly versus #558 (9,140 → 9,031), but L1 fell from 12,044 to 12,285
and total hits fell to 2,242. H23 is **REFUTED**; H24 is **SUPPORTED**: with active
`s1/s2/s3` gradients, L2 remains 1,066 above graphwedge, so the next lever is the L2
codebook/assignment rather than another prefix loss. H22 is **INCONCLUSIVE** because the
prefix-vacuum change did not recover L2.

Full report: `results/research/issue560/VERDICT.md`.
