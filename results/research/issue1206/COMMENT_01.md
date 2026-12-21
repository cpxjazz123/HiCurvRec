## Issue #1206 progress: mechanism, targets, SID runs complete; token layout expanded

### Mechanism implemented (FROZEN boundary; target generator + candidate trees only)

- Added `Stage5ViewFusion` with optional per-view post-projection L2 normalization and residual adaptive weights `w=(1-alpha)/|M| + alpha*a`, alpha=0.5.
- Added `G1_uniform`, `G1`, `G2`, `G1_G2` target specs in the Stage2 target MCP (`tools/stage5_runtime`).
- Diagnostics record attention/effective-weight entropy, max, quantiles, per-availability strata, actual vector norms, weighted-vector shares, cancellation ratio, and per-view masking response.

### Tests and determinism

- TDD red→green: `10 passed` (`tdd_red.txt`, `tdd_green.txt`).
- Stage2 target runtime + view contract suite: `32 passed` (`stage5_suite.txt`).
- Candidate tree tests: each `18 passed` (four trees).
- Four targets generated with Stage2 MCP `verify_repeat=true`; each had two independent worker processes with bitwise-identical target, digest and arrays.
- Frozen full-view projection-normalization equivalence: max abs diff `1.19e-7`, mean cosine `1.0` over 9885 valid rows (roundoff only).

### Target/SID summary

| Arm | target sha256 (prefix) | Stage2 target final corr loss | effective rank | Stage3 SID run_id | SID sha256 (prefix) | L3 collision | L1 hard ER | raw SID max col4 |
|---|---|---:|---:|---|---|---:|---:|---:|
| G1_uniform | `27b687f8` | 0.530548 | 25.8138 | `stage2_3f6d6513dca14ad99147617863b03edd` | `9285d337` | 0.030236 | 0.856693 | 789 |
| G1 | `85738421` | 0.521111 | 27.9405 | `stage2_ffc459c52e2c4cec82c37d0940aec09e` | `f5b41811` | 0.024693 | 0.872275 | 778 |
| G2 | `aa102139` | 0.524768 | 28.0181 | `stage2_6872f097f0e044a7bd76fa51781ea674` | `bab80513` | 0.022173 | 0.863192 | 787 |
| G1_G2 | `3237d609` | 0.523698 | 27.8497 | `stage2_cfdd5c8b63be4fa982f29312fa79e0fc` | `fcc7bf90` | 0.031344 | 0.841515 | 782 |

### Token-layout issue (explicitly handled per issue text)

The prior common layout `semantic=788/base_user=789/EOS=790/vocab=791` accepts max raw SID 787 (`max_sid_token=788`). `G1_uniform` has raw SID max 789 (`max_sid_token=790`), which exceeds the fixed semantic bound and would be rejected by `GenRecDataset`. Per the issue rule: no truncation and no single-arm expansion. The shared layout is expanded to:

`semantic=790, base_user=791, EOS=792, vocab=793`

`test_fixed_token_layout.py` passes (2 passed). Because vocab/EOS change the T5 embedding table, Stage4 T5 will be run under this single common layout for the four new arms **and** the comparable locked controls `G_full`, `G_uniform`, `G` (old 791/790 outcomes retained only as superseded history).

### Next

Run formal Stage4 T5 (150 epochs, beam 20, deterministic) for `G_full`, `G_uniform`, `G`, `G1_uniform`, `G1`, `G2`, `G1_G2` under layout 793/792; save per-sample Top-10 hit arrays; run Stage5 diagnostics; write unified report and close issue.
