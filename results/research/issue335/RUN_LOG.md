# Issue #335 — RUN LOG

## Acceptance list (frozen from the issue body, sha256 456634f20261a4a1…)

C1. Per-group five-piece verification for R2 archives 116–131 (16 groups): SID/checkpoint/trace
    identities, splits and seeds; all 16 listed.
C2. Main analysis only on protocol-consistent groups with Stage2 and Stage3 both confirmed seed 42;
    seed 43 and 122 listed separately; other seeds/unknown excluded from the main acceptance.
C3. A fixed smoothed historical-transition predictor built from the training sequences, same
    config/budget per frozen SID, an independent validation population; pre-frozen main metrics:
    the historical L1 Top-20 gain over the frequency-only baseline and the L2 MRR gain given the
    true L1; raw metrics, code-frequency priors, coverage and P/N/C reported; the predictor never
    sees Stage3 test results.
C4. From the archived test decode traces: the true prefixes' beam entry, conditional survival,
    first drop, full-SID survival and item Top 10; the L2 pairing on the same-sample pairs where
    both groups preserve the true L1.
C5. The full-SID-in-beam share × conditional hit vs Recall@10; other hit paths listed separately.
C6. Paired effects, user-level intervals, per-model rank associations, leave-one-series-out; the
    decoding identities separated from the cross-model predictive relationships; a Stage2
    diagnostic recommended only if a metric has a consistent direction across matched series and
    the corresponding step's survival advantage transfers to the final hit; sample/matching
    boundaries stated.

## INFRA_MODE

FROZEN: the issue body reads "按本次授权只分析 R2 116–131 的 16 个已归档 SID，不重训
Stage2/Stage3，不改正式解码" (analysis-only; no training).

## Training decision

No training: the acceptance metrics are recomputed from the archived SIDs/traces (issue paragraph
1: "只分析…不重训").

## Mechanism scope

Analysis scripts and evidence files under results/research/issue335/ only; the SID/trace/checkpoint
files are read-only inputs.
