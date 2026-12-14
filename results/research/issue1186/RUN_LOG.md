# Issue #1186 run log

- **Stage2:** `stage2_5b32a2d0d3914cbd89fca98af92ab7ba`; 1000 epochs; single GPU;
  4-code unique 9,922/9,922; G1 0/9,922; SID SHA
  `88040b2e9e31ff5e38a581778083b85c826acaeec375b9f056c2d32285d1114e`.
- **Stage3:** 150 epochs; count-only; beam 20; n_eval 24,772.
- **Result:** L1 9,420 / L2 2,716 / L3 2,572 / full 1,621;
  Recall@10 0.0654368; NDCG@10 0.0511245.
- **Verdict:** `NEGATIVE_VALID`; L1 gate 11,604 and full gate 2,136 both fail.
- **Not run:** Stage4, R2, replay, rerank, postprocess.
