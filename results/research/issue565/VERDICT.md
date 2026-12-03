# Issue #565 verdict — CurvKernelRQ

## Outcome

The mechanism is implementation-clean and completes the full Stage2 -> SID ->
Stage3 -> Stage4 -> R2 chain.  The **phase-A recall gate fails by 11 hits**:

$$
2451 + 30 = 2481,\qquad \text{candidate}=2470.
$$

No retry, seed, ablation, permutation, or reference retraining was performed.

## Stage2 and gate

| quantity | value |
|---|---:|
| run | `stage2_57b970aa3a534d4daa932b99212aa0af` |
| SID SHA256 | `3859fdc041ef776b3be5da6697a7dc743b3b0bfa1dbd121ccf61923eabf6bb95` |
| three-level collision | `0.03829873009473894` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| raw unique SIDs | `9,542 / 9,922` |
| L1 hard ER | `18.9531536015` |
| L1 positive / negative rate | `0.1112950105 / 0.0058721104` |
| quant_error diagnostic | `0.1337393276` (warning) |
| effective_rank diagnostic | `11.7397258395` (warning) |
| gate | **`allow=true`** |

Calibration: `c* = [-0.31871453, 0.62221783, 0.66094804, 0.64508620]`,
`tau=0.66094804`, `sigma=5.23776961`; 230,728 motif edges; kernel weights
`min=0.22303728`, `max=0.98026522`, `mean=0.64838658`.  The target SHA256 is
`ce26878323f66f654d2652377501523321895d932c291f7a6fa831262e9f6058`.

## Stage3

| quantity | value |
|---|---:|
| generation | `Dec-03-2026_23-28-32` |
| n_eval | `24,772` |
| hits | `2,470` |
| Recall@10 | `0.09970934926529954` |
| Recall@5 | `0.07879864362990473` |
| nDCG@10 | `0.07310965428495116` |
| L1 / L2 / L3 / full-SID first failure | `12,481 / 7,751 / 1,286 / 784` |
| conditional L2 given L1 | `0.3693759662` |
| conditional L3 given L2 | `0.7167400881` |

Paired row-level changes versus the frozen references:

| reference | hits | difference (candidate − reference) |
|---|---:|---:|
| #501 graphwedge | 2,451 | **+19** |
| #550 CurvDiff | 2,453 | **+17** |
| base_rq | 2,093 | **+377** |
| R2 163 | 2,550 | **−80** |
| R2 123 | 2,566 | **−96** |

## Stage4 / R2

- Stage4: `PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/stage4/audits/audit_20261203T123824Z.json`).
- R2: six pieces uploaded to `r2:genrec/253/` with all hashes in
  `results/research/issue139/r2_ledger.json`.

## Hypotheses

- **H31 SUPPORTED:** internal curved residual recurrence was the failure mode
  of #562/#564.
- **H32 SUPPORTED:** the external geodesic kernel avoids collapse and passes the
  SID gate (`0.0383` collision); it also improves #501 by +19 hits.
- **H33 REFUTED:** the external kernel does not reach the phase-A line
  (`2,470 < 2,481`).
- **H34 UNTESTED:** the failure is a recall shortfall, not a collapse, so the
  assignment/capacity fallback was not exercised.

## Knowledge increment

Moving geometry outside the quantizer works as a stability fix: collision falls
from `0.8539` to `0.0383`, the L1 codebook fills (`252` codes), and Stage4/R2
pass.  The remaining gap is quality, not implementation: `+19` / `+17` over
#501/#550 is below the required `+30`.  Any next issue should improve the
geodesic target's ranking signal without retraining this arm or relaxing the
frozen gate.
