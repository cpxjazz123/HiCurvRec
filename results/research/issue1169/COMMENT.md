## #1169 zero-flow continuity fixed

- `zero_flow_tokens` now carries each generated `T_v62` result to the four-code
  export path; a moved target raises instead of silently returning Phase 1.
- `test_v62_freeze.py` covers `eta=0`, all `kappa=0`, and all `kappa=c` through
  `zero_flow_tokens` + `extend_anchor_collisions`, with a tail-perturbation
  negative control.
- Candidate `97 passed`; Stage2 identity `18 passed`.
- `#1167` 38/38 and `#1168` 22/22 hashes resolve; zero phantom SHA.
- No training/SID/Stage3/Stage4/rerank.
