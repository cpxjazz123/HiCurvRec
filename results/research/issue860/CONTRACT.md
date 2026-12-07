# Issue #860 CONTRACT — reproduce guide (no training)

- issue: #860
- body sha256: 4fed5995b42152bb21c0fb2ccadc317b62065bbe7dca57c6018743a761f8b470
- locked repo SHA: 89ee7856469cca1cb9d8b6e8b5224a4a95ac7426
- INFRA_MODE: **FROZEN** (read-only; outputs only in results/research/issue860/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. REPRODUCE_GUIDE_V23.md: five frozen trees + Git SHAs + model zero-diff command; offline
    single-operator verification commands; exact Stage2 (per-rank 1024 / global 4096 / 1000 epochs /
    seed 42) -> C3 gate -> Stage3 (150 epochs, seed 42, beam 20) -> Stage4 command templates,
    all grounded in FINAL_AUDIT_INDEX.json.
C2. test_reproduce_guide.py: static validation of every referenced path, script, SHA and parameter.
