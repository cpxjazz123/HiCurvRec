# Issue #673 report — SimplicialCurvDiffusionRQ (m3)

## Verdict

**Negative for the m3 2-simplex expert.** Official Stage3: **2,281 / 24,772** hits (`R@10 = 0.0920797675`), below S(m3)=2,397 by **−116**, below baseline_ref 2,367 by **−86**, and below the frozen #488 single run 2,468 by **−187**. The face channel did not close the m3 gap.

## Stage2

| item | value |
|---|---|
| run | `stage2_a13ee202ab724effbfae024526250d29` |
| recipe | 4 ranks × 1024, grad-accum 1, global batch 4096, 1000 epochs, seed 42 |
| wall time | 49 s |
| SID | `…/result/item_sids.json`, sha256 `b16e83f2d77957a79f312bc02bcb6bcf15f3d8ea6821efb7655c3a01e031cbe2` |
| collision | `0.0291272` (train count), `0.0287240` (layer record) |
| occupancy | `[251, 256, 256]`; L1 max bucket 166 |
| `l1_hard_er` | `11.5618216` |
| prefix hit | positive `0.0717746`, negative `0.0062079` |
| L3 refinement gain | `0.7512091` bits |
| distinct | L2 prefixes `6797`, trigrams `9637`, full `9922` |
| target | `results/research/issue673/graphm3_simplicialcurv_coords.npz`, sha256 `f1876301…`, digest `8d1104f5…`, coverage `0.7913727` |

## Mechanism audit

| item | value |
|---|---|
| λ | `0.4290848290` (mean training local clustering; not test-tuned) |
| triangle faces | `204,756` |
| motif edges | `73,447` |
| `w_T` / `κ_σ` | edge weights in [0,1]; face κ mean `0.5` |
| face-channel edges | `73,447` (support ratio vs motif edges `1.0`) |
| spectral difference vs P_E | absolute `9.0996050`, relative `1.4155060` |
| λ=0 | all arrays and `content_digest` equal `graphm3.build_arrays` |
| zero-face degeneracy | `P_T` empty; no NaN |

## Stage3

| item | value |
|---|---|
| generation | `Dec-05-2026_23-58-10` |
| hits / rows | **2,281 / 24,772** |
| R@10 | `0.0920797675` |
| R@5 | `0.0755288229` |
| Stage4 | PASS (`audit_20261205T130818Z`), `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/359/` |
| trace | four shards, `rank_mismatches=0` |

### Paired against references

| reference | hits | delta | delta pp | gained | lost |
|---|---:|---:|---:|---:|---:|
| baseline_ref m3 | 2,367 | **−86** | −0.3472 | 393 | 479 |
| #488 single | 2,468 | −187 | −0.7549 | 386 | 573 |
| base_rq | 2,093 | +188 | +0.7589 | 832 | 644 |
| R2 163 | 2,550 | −269 | −1.0859 | 344 | 613 |
| R2 123 | 2,566 | −285 | −1.1505 | 575 | 860 |
| v2 m3 #648 | 2,301 | −20 | −0.0807 | 422 | 442 |

### First-loss and conditionals

| item | value |
|---|---|
| first loss L1 / L2 / L3 / full | 13,384 / 7,626 / 809 / 672 |
| conditional L2\|L1 | 0.3303477 |
| conditional L3\|L2 | 0.7849548 |
| conditional full\|L3 | 0.7724348 |
| zero-hit share L1 / L2 / L3 / full | 0.5402874 / 0.8481350 / 0.8807928 / 0.9079202 |
| ER (`l1_hard_er`) | 11.5618216 |

## Decision

S(m3)=2,397 not reached; implementation and λ=0 equivalence are clean, so this is an experimental failure, not a bug. **Do not proceed to another motif.** The next step on m3 must be another expert mechanism with a new structural hypothesis; the face-channel hypothesis is now recorded as negative.
