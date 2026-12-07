# Issue #868 CONTRACT — reference provenance index (no training)

- issue: #868
- body sha256: ea1cd4fb7896b873eca17ff001d6cf9657e26b49ceed7920c240a577d03bf6a8
- locked repo SHA: 9a5a622c63f33e0e19c1409e5ff8f6e383f16ed0
- INFRA_MODE: **FROZEN** (read-only; outputs only in results/research/issue868/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. REFERENCE_PROVENANCE_V23.json/md: every baseline seed, Stage-1, historical single-kernel,
    base_rq and R2 163/123 reference traced to its Issue, arm, generation, test_final.json, measured
    hits@10/R@10, SID SHA and R2 number (when archived).
C2. test_reference_provenance.py: re-executes every referenced artifact, matches the SID/R2 ledger
    and asserts equality with issue857 MAIN_TABLES.json (baseline seeds/mean, Stage-1, best, refs).
