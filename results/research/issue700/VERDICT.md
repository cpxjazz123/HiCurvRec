# Issue #700 verdict

## Acceptance checklist

| # | requirement | result | evidence |
|---|---|---|---|
| C1 | baseline and target hashes match R2 205 and frozen constants | PASS | `results/research/issue700/RUN_LOG.md`; `graphffl.py` e9df67f3…, `train_rqvae.py` 99b86094…, `model/*` match; target 35653c73… |
| C2 | three Stage2 runs with distinct run ids and SID exports | PASS | `stage2_b9ae…`, `stage2_74ab…`, `stage2_6727…`; 1000/1000 each |
| C3 | per-run SID sha, L3 collision, l1_hard_er recorded before Stage3 | PASS | `stage2_metrics_r{1,2,3}.json` and canonical `results/stage2_RQ-VAE/TIGER_2018_graphffl_rq/stage2_metrics/<sid>.json` |
| C4 | three Stage3 runs, 150/150, beam 20, 24,772 rows | PASS | `Dec-06-2026_08-42-58`, `…08-57-46`, `…09-10-38`; each `test_final.json` |
| C5 | per-run hits/R@10, Stage4 verdict, archive_ready, R2 number | PASS | table below; audits `…215141Z`, `…220602Z`, `…221833Z`; R2 369/370/371 |
| C6 | range min/median/max, #498 separate | PASS | `analysis.json`: 2,206 / 2,307 / 2,324; #498=2,304 excluded |
| C7 | baseline_ref = max; S = +30 | PASS | 2,324 and 2,354 |
| C8 | re-evaluate #683/#685/#665 and next step | PASS | all fail; next ffl mechanism Issue required |
| C9 | six-piece R2 archive each, ledger entries | PASS | ledger keys under 369/370/371, 46 files each |
| C10 | evidence, commit, issue comment/close | PASS after push | this directory + commit |

## Per-run results

| run | hits | R@10 | Stage4 | R2 |
|---|---:|---|---|---|
| R1 | 2,307 | 0.0931293396 | PASS | 369 |
| R2 | 2,206 | 0.0890521557 | PASS | 370 |
| R3 | 2,324 | 0.0938155983 | PASS | 371 |

## Calibration

- Original #498 single draw: 2,304 (disclosed, excluded).
- Rerun span 118 hits (`max-min`), below the issue's 150 "large" flag.
- **baseline_ref(ffl) = 2,324**, **S(ffl) = 2,354**.
- The single draw was 20 below the rerun max and inside the observed range; the
  m3 overstatement hypothesis is refuted for ffl.

## Re-evaluation

| expert | hits | vs S=2,354 |
|---|---:|---|
| #683 | 2,321 | FAIL (−33) |
| #685 | 2,264 | FAIL (−90, record only) |
| #665 | 2,253 | FAIL (−101, record only) |

## Root cause / knowledge increment

- H1 (single draw overstates maximum) **REFUTED**.
- H0 (single draw representative) **SUPPORTED**.
- H2 (run-to-run variation exists) **SUPPORTED**; measured span 118, driven mostly
  by the low R2 draw, while R1/R3 bracket the original.

## Infra boundary

`results/research/issue700/infra_drift.json`: no added/removed/changed files in the
protected trees (`ok=true`). No `tools/`, `assets/`, Skill or `CLAUDE.md` change.

## Close checks

1. Production code implemented: yes (no mechanism change; frozen tree rerun).
2. Necessary tests executed: yes (Stage2 real-entry admission each run, Stage3
   frozen protocol, Stage4 audit each run).
3. Required training completed: yes (three full Stage2/Stage3 chains).
4. Infra boundary respected: yes (snapshot had no drift).
5. Executable work remaining: no for this calibration; the issue-directed next
   step is a new ffl expert mechanism Issue.

## Decision

**COMPLETED.** ffl is not passed. Next autonomous step: open the next ffl expert
mechanism Issue (magnetic Laplacian complex-phase embedding).
