# Issue #700 report — frozen graphffl baseline calibration

## Runs (same frozen tree, seed 42, 1000 Stage2 epochs, 150 Stage3 epochs, beam 20)

| run | Stage2 run_id | final SID sha256 | L3 collision | l1_hard_er | Stage3 generation | hits / 24,772 | R@10 | Stage4 | R2 |
|---|---|---|---|---:|---|---:|---|---|---|
| R1 | `stage2_b9ae1f74cdab4279b444c6b1e1fe762c` | `14d0b034de6d38ed654810a16cd4a9495d6a2cdbf93f5af76a12360d43fef9bf` | 0.0684338 | 15.04652 | `Dec-06-2026_08-42-58` | 2,307 | 0.0931293396 | PASS | `r2:genrec/369/` |
| R2 | `stage2_74ab2f0695614004a22d49e10d33c4cb` | `8359ad4d7c7efc561235c5624982cb5d3f63edc3b99a74fbccb45342d65de8c4` | 0.0777061 | 13.37956 | `Dec-06-2026_08-57-46` | 2,206 | 0.0890521557 | PASS | `r2:genrec/370/` |
| R3 | `stage2_672760800f0c42209eba032da68aaee7` | `defd35dcbc6f073872a75497bfbb64cf05ba1ea1a4ec292ae1ee445ceb7a667c` | 0.0781093 | 14.31701 | `Dec-06-2026_09-10-38` | 2,324 | 0.0938155983 | PASS | `r2:genrec/371/` |

Stage4 audits: `audit_20261205T215141Z`, `audit_20261205T220602Z`,
`audit_20261205T221833Z`; all PASS, `archive_ready=true`, `issues=[]`.

## Range and calibration

- Original #498 draw `Dec-02-2026_21-47-21`: **2,304** hits, R@10 0.0930082351
  (disclosed, **excluded** from the range).
- Three-run range: **min 2,206 / median 2,307 / max 2,324**; span **118**.
  The issue's large-fluctuation flag is >150, so the span is material but below
  that threshold.
- `baseline_ref(ffl) = **2,324**` (three-run maximum).
- `S(ffl) = 2,324 + 30 = **2,354**`.

The single #498 draw (2,304) was 20 below the rerun maximum and inside the
observed range; the m3-style overstatement did not reproduce for ffl.

## Re-evaluation

| expert | hits | new S(ffl) | verdict |
|---|---:|---:|---|
| #683 directed-curvature | 2,321 | 2,354 | **FAIL**, 33 below |
| #685 bispectral product | 2,264 | 2,354 | FAIL, 90 below (record only) |
| #665 | 2,253 | 2,354 | FAIL, 101 below (record only) |

## Per-run paired rows vs #498

| run | gained | lost | delta hits |
|---|---:|---:|---:|
| R1 | 396 | 393 | +3 |
| R2 | 360 | 458 | −98 |
| R3 | 405 | 385 | +20 |

## Conclusion

ffl remains **not passed**. `#683` is below both the new baseline reference and
the new success threshold. Per the issue's rule, the next step is a new ffl
expert mechanism Issue (magnetic Laplacian complex-phase embedding).
