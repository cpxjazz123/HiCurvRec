# Issue #792 report — graphm3 K_geo v11 full run (Stage2/3/4)

Generation: `results/stage3_T5Train/TIGER_2018_graphm3_geokernel_v11_rq/logs/Amazon_2018_Instruments/Dec-07-2026_12-38-36`
Stage2 run: `stage2_52625d218fc2484693c497faff5e1598` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
SID sha256: `81ae1435bab32b69a165be1750a4800b5326886413e690c74f288aabfb7f4225`
Stage3 checkpoint sha256: `fcdccd9a21febc2a68a32aef6c42c954d0a71e6bea115b95d8ba6a12d158458f`
Archive binding sha256: `5f13f34b28b5e4502fc8178f712c3c4e52e63cbfb5272616774734e7603070e6`

## Headline

`test_final.json` and the independent four-shard reduction are identical.

| metric | value |
|---|---:|
| hits@10 | **2,297 / 24,772** |
| Recall@10 | **0.09272565800096884** |
| Recall@5 | 0.07407556919102212 |
| NDCG@10 | 0.0686129664138275 |
| frozen gate (#653 three-seed mean) | 2,301.33 |
| verdict | **FAIL (−4.33 hits, −0.0175 pp)** |

Protocol: 4-rank DDP, per-rank 1,024, global 4,096, 150 epochs, seed 42, beam 20, same-run
trace; `rank_mismatches=0`; Stage4 `PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T014831Z.json`).

## Paired comparison (same 24,772 rows, trace row order)

| reference | ref hits | Δ hits | gained | lost |
|---|---:|---:|---:|---:|
| `#653` seed A | 2,367 | −70 | 370 | 440 |
| `#653` seed B | 2,237 | **+60** | 450 | 390 |
| `#653` seed C | 2,300 | −3 | 409 | 412 |
| `#653` mean (gate) | 2,301.33 | **−4.33** | — | — |
| `stage1_579` | 2,366 | −69 | 391 | 460 |
| `v7_763` | 2,377 | −80 | 404 | 484 |
| `v5_756` | 2,296 | +1 | 411 | 410 |
| `base_rq` | 2,093 | +204 | 853 | 649 |
| R2 163 graphcoord | 2,550 | −253 | 388 | 641 |
| R2 123 beh | 2,566 | −269 | 599 | 868 |

A mean cannot be paired row-wise; the three seed generations are paired individually. The
candidate sits inside the seed spread (−70 … +60) but below the seed mean by 4.33 hits.

## Layer diagnostics (from `decode_trace.npz`)

| item | v11 m3 | seed A | seed B | seed C | v7 #763 | v5 #756 |
|---|---:|---:|---:|---:|---:|---:|
| first loss L1 / L2 / L3 / full | 12,033 / 8,344 / 1,249 / 849 | 11,641 / 8,673 / 1,263 / 828 | 12,080 / 8,470 / 1,217 / 768 | 12,126 / 8,253 / 1,215 / 878 | 11,749 / 8,644 / 1,164 / 838 | 11,938 / 8,412 / 1,339 / 787 |
| conditional L2 given L1 | 0.3450 | 0.3395 | 0.3327 | 0.3474 | 0.3363 | 0.3446 |
| conditional L3 given L2 | 0.7158 | 0.7167 | 0.7117 | 0.7234 | 0.7342 | 0.6972 |
| zero-hit L1 / L2 / L3 / full | 0.4858 / 0.8226 / 0.8730 / 0.9073 | — | — | — | — | — |
| `l1_hard_er` | 16.1745 | — | — | — | — | — |
| SID L3 collision | 0.072667 | — | — | — | — | — |

The m3 target improves the L3 conditional over v5 (`0.7158` vs `0.6972`) and has fewer L1
first-losses than every seed except A, but the L2 step is only mid-pack and the full-SID stage
costs 849 rows — enough to miss the mean by 4.3 hits.

## Kernel and Stage2 audit

- Kernel recomputed from the frozen #572 m3 calibration: `[0.483652, 1.071741]`,
  q25/q50/q75 `0.8395 / 0.9117 / 0.9632`, mean `0.891380`, enhanced `8.10%` / damped `91.90%`;
  drift versus the #791 identity `0.0`.
- SID: L1/L2/L3 collision `0.976214 / 0.434086 / 0.072667`, occupancy `236/256/256`,
  `l1_hard_er 16.174541`, L1 P/N `0.115897 / 0.007165`, enrichment `1.790353` bits,
  `l3_refinement_gain_bits 1.073552`.
- Admission gate: `allow=true`, collision `0.0727 < 0.40`; quant error `0.061` and effective rank
  `4.20` inside the diagnostic band, no warnings.

## Knowledge increment

- The v11 mechanism is not recall-positive on the triangle motif: it loses to the #653 seed mean
  by 4.3 hits, and to the stage-1/v7 arms by 69/80. Since §19g forbids a second seed, the result
  stands as measured.
- The m3 field's own layer signature is mixed: L3 improves over v5, L2 is mid-pack, and the
  full-SID stage is the costliest in the family measured here.
- Combined with #786 (wedge `+118`) and #788 (m4 `+34`), the transfer is motif-dependent: a
  better target coordinate is not sufficient on m3, so the next iteration must analyse why the
  triangle-motif geometry interacts differently with the quantiser rather than adjusting the
  kernel constants (no tuning was applied).
