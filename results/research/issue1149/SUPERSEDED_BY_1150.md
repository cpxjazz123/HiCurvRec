# Superseded by Issue #1150 (v60c)

The #1149 `INERT_READOUT` verdict was caused by an inverted readout gate:
it compared `1 - residual` against `>= 0.10`. Issue #1150 corrects the gate to
the non-absorbable residual ratio `||Delta - W*r|| / ||Delta|| >= 0.10`,
stores both the first-minibatch and 1,024-item estimates, and recomputes the
evidence hashes. The authoritative result is
`results/research/issue1150/OFFLINE_CHECK.json`; this directory is retained as
the historical negative record only.
