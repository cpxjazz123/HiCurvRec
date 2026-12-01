# Issue #394 contract

- Base: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` copied file by file; Git SHA and
  per-file hashes recorded.
- Mechanism increment: fixed curvature -1 Poincare ball readout. `s = atanh(0.5) / median`
  Euclidean norm of valid target rows; `exp_0(sv) = tanh(s||v||) v / ||v||`; radius clamped to
  `1 - 1e-5`; loss is Huber(delta=1) on `d_B / (2 s sqrt(32))`, mean over valid rows, multiplied
  by the frozen graph weight (0.02 cap).
- Unchanged: frozen GraphCoord target, isolated mask, weight ramp, public hard quantization,
  Sinkhorn assignment, SID export and Stage3 protocol.
- Falsifiable prediction: if first-code ranking loss is geometric, Stage3 Recall@10 should exceed
  the corrected role readout 0.091716; GraphCoord 0.102939 is the reference ceiling.
- Required evidence: known-value/zero/coincident/boundary tests, gradient and reload tests,
  target/prediction clamp fractions, target SHA/digest, Stage2 metrics before Stage3, R2 archive.
