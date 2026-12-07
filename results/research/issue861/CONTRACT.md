# Issue #861 CONTRACT — curvdiff calibration input audit (no training)

- issue: #861
- body sha256: 9530538e25d5dd85ce8fd267d1570a91d1009abe66819b2f7185d2911b16a7ac
- locked repo SHA: b0315072093b8e0ea2da9c6908a9ba491ebcb4e2
- INFRA_MODE: **FROZEN** (read-only; outputs only in results/research/issue861/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. DIAGNOSIS.md/DIAGNOSIS.json: quantitative audit of the five frozen curvdiff calibrations
    (block-distance correlation, block_scales vs sigma q50 mismatch, per-block variance/effective
    rank, k-NN fidelity of coords / per-block z-scored / raw to the motif adjacency), and a legal
    v26 decision.
C2. If a legal pure-calibration fix passes five-motif compatibility: v26 tests; otherwise a
    quantitative REFUTED table closes the issue.
