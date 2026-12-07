# Issue #795 report — graphm3 K_geo v12 full run (Stage2/3/4)

Generation: `results/stage3_T5Train/TIGER_2018_graphm3_geokernel_v12_rq/logs/Amazon_2018_Instruments/Dec-07-2026_13-30-29`
Stage2 run: `stage2_9a3b869693574d2e9e118c1f031b1439` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
SID sha256: `112c2a09a9ffd4186968b41f17716a3d880d3a430ed23df3915b7160fbe90c43`
Stage3 checkpoint sha256: `fe80c933cf9bf42e5903d27c5018b0e93f6113d7b7abde7a50562a3a0e96b12e`
Archive binding sha256: `c8a57b846c7c510123c3fc05d78c5227ed818ce43d359b8b0a2eb20c57f8a0f2`

## Headline

`test_final.json` and the independent four-shard reduction are identical.

| metric | value |
|---|---:|
| hits@10 | **2,187 / 24,772** |
| Recall@10 | **0.08828516066526723** |
| Recall@5 | 0.07137090263200388 |
| NDCG@10 | 0.06671328460958371 |
| frozen gate (#653 three-seed mean) | 2,301.33 |
| verdict | **FAIL (−114.33 hits, −0.4616 pp)** |

Protocol: 4-rank DDP, per-rank 1,024, global 4,096, 150 epochs, seed 42, beam 20, same-run
trace; `rank_mismatches=0`; Stage4 `PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T024002Z.json`).

## The target is bit-identical to v7's

The v12 target digest is `a0955d499ed7527dba72254f404ef6d83e0bf16cdd348c04a20b25b876deb437`
— the same content digest as the v7 target (`#761`), and the v12 provenance/identity confirm the
same array schema and scalars. The v7 tree's trainer has the same frozen constants (no protocol
difference found), yet v7's generation scored `2,377` on that target while this fresh Stage2/Stage3
run scored `2,187`. The 190-hit spread is therefore run variance (Stage2 SID from the same seed
recipe but different numerical trajectory), not a target difference. §19g forbids a second seed,
so the measured result stands as the single-seed outcome for v12.

## Paired comparison (same 24,772 rows, trace row order)

| reference | ref hits | Δ hits | gained | lost |
|---|---:|---:|---:|---:|
| `#653` seed A | 2,367 | −180 | 285 | 465 |
| `#653` seed B | 2,237 | −50 | 342 | 392 |
| `#653` seed C | 2,300 | −113 | 324 | 437 |
| `#653` mean (gate) | 2,301.33 | **−114.33** | — | — |
| `stage1_579` | 2,366 | −179 | 289 | 468 |
| `v7_763` | 2,377 | −190 | 310 | 500 |
| `v11_792` | 2,297 | −110 | 376 | 486 |
| `v5_756` | 2,296 | −109 | 308 | 417 |
| `base_rq` | 2,093 | +94 | 765 | 671 |
| R2 163 graphcoord | 2,550 | −363 | 334 | 697 |
| R2 123 beh | 2,566 | −379 | 520 | 899 |

## Layer diagnostics (from `decode_trace.npz`)

| item | v12 | seed A | seed B | seed C | v7 | v11 |
|---|---:|---:|---:|---:|---:|---:|
| first loss L1 / L2 / L3 / full | 11,801 / 8,812 / 1,185 / 787 | 11,641 / 8,673 / 1,263 / 828 | 12,080 / 8,470 / 1,217 / 768 | 12,126 / 8,253 / 1,215 / 878 | 11,749 / 8,644 / 1,164 / 838 | 12,033 / 8,344 / 1,249 / 849 |
| conditional L2 given L1 | 0.3206 | 0.3395 | 0.3327 | 0.3474 | 0.3363 | 0.3450 |
| conditional L3 given L2 | 0.7151 | 0.7167 | 0.7117 | 0.7234 | 0.7342 | 0.7158 |
| zero-hit L1 / L2 / L3 / full | 0.4764 / 0.8321 / 0.8800 / 0.9117 | — | — | — | — | — |
| `l1_hard_er` | 12.9266 | — | — | — | — | — |
| SID L3 collision | 0.072768 | — | — | — | — | — |

The v12 run has the best L1 first-loss count in this table (11,801) but the weakest `L2|L1`
(0.3206), which is where the 114-hit miss is produced.

## Kernel and Stage2 audit

- Kernel (unchanged from #794): `[0.855169, 1.123861]`, q25/q50/q75
  `0.9078/0.9854/1.0757`, mean `0.990809`, enhanced `47.61%` / damped `52.39%`,
  `negative_mass 0`, `asymmetry 0`, max abs drift `0.0`.
- SID: L1/L2/L3 collision `0.976315 / 0.445575 / 0.072768`, occupancy `235/256/256`,
  `l1_hard_er 12.926623`, L1 P/N `0.099225 / 0.007676`, enrichment `2.358628` bits,
  `l3_refinement_gain_bits 1.090492`.
- Admission gate: `allow=true`, collision `0.0728 < 0.40`; quant error `0.061` and effective rank
  `4.11` inside the diagnostic band, no warnings.

## Knowledge increment

- The target is not the bottleneck: an identical target (v12 ≡ v7 digest) produced 2,187 here and
  2,377 for v7. The 190-hit spread is Stage2/Stage3 run variance under the frozen single-seed
  protocol, and it is larger than the 4.33-hit gap that separated v11 from the gate.
- This makes the `#792` FAIL and this FAIL statistically indistinguishable from each other and
  from the gate under the one-run-per-mechanism rule; no mechanism conclusion can be drawn from
  either measurement alone. Repeating a seed is forbidden, so the next step must change the
  mechanism or the Stage2 recipe through an authorised new issue, not re-run this one.
- The v12 kernel itself met its design targets (v7/wedge fidelity to machine precision); the
  recall outcome is dominated by the training run's variance on this motif.
