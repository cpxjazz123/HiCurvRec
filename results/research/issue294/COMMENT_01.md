## #294 — acceptance frozen; INFRA_MODE=FROZEN; three Stage2 runs (candidate + two matched controls)

**Acceptance list** (M1–M6) in `results/research/issue294/RUN_LOG.md`; issue body sha
`48a2a431cb5a81d2`.

**Design**: the auxiliary term is a one-sided penalty on the Jensen–Shannon divergence between the
two endpoints' L1 soft assignments (softmax over the existing L1 distances, codebook detached), with
the per-pair upper bound prescribed by the conditional curvature percentile (higher percentile →
stricter bound; missing curvature → excluded). Soft-assignment temperature, bound range and the aux
coefficient are calibrated on the training distribution and frozen. Codebook gradients are frozen in
the aux branch; only the encoder is updated. 2018/1000-epoch protocol; native baseline = the frozen
`beh_rq` run; controls = the conditional co-occurrence percentiles and the within-cell shuffled
curvature percentiles, same coverage/bounds distribution.
