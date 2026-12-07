# Issue #869 CONTRACT — external baseline comparison (no training)

- issue: #869
- body sha256: 5fe7e9919fa7913c05c4dca9485b6e54c09368106a76a9787264d7cff6435a3c
- locked repo SHA: 15ec7c78d5de7229dc7533a893236330d101fed9
- INFRA_MODE: **FROZEN** (read-only; outputs only in results/research/issue869/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. BASELINE_COMPARISON_V23.json/md + LATEX_BASELINE_COMPARISON_TABLE.tex: the completed external
    tokenizer baselines and the five K_geo v23 arms under the frozen protocol (n_eval 24,772,
    150 epochs; beam 20 and seed 42 are frozen trainer constants), with hits/R@10/R@5/NDCG@10/@5
    and deltas vs base_rq, the v23 best and the v23 mean.
C2. test_baseline_comparison.py: re-opens every referenced test_final.json and matches the table
    cell by cell; the archived-generation note is verified against the ledger SIDs.
