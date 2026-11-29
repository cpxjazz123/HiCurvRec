## #300 — acceptance frozen; INFRA_MODE=FROZEN; three arms (native + co-occurrence + triangle branch)

Acceptance Q1–Q3 in `results/research/issue300/RUN_LOG.md`; body sha `f1678297597c7cf0`.

Per the issue, the offline persistence statistic is diagnostic only — no training admission gate.
The additional branch keeps its own sampler stream and softmax denominator; the two arms differ only
in the extra-positive rule (matched co-occurrence stratum; co-occurrence order vs triangle-first);
the extra negatives are shared item by item; the native path and all other training conditions are
frozen. The primary comparison is triangle vs co-occurrence on P with the paired CI lower > 0 and
N/C not risen; each arm also reported vs the native baseline.
