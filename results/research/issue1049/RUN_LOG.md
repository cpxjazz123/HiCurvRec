# Issue #1049 — U5 CATR first segment (no training)

- Issue body SHA-256 `75c91f7029d96216eb479bd68e22905f5178f457c0844b31c4347fe1d7227374`; frozen at HEAD `cce1e1be950a7f2d48c156a5722e7df28c4121e8`.
- `INFRA_MODE = FROZEN`: the issue authorizes candidate trees, `catr.py`, `rerank.py`, tests and a read-only
  headroom scan only; it forbids Stage2/SID/Stage3/Stage4 and any change to `tools/`, `stage3_T5Train/`, `assets/`.
- Scope: five candidates copied from `graphcoord/TIGER_2018_graph<m>_rq`; the only trainer diff is the
  `ARM_NAME` identity block. `model/*.py` 20/20 byte-identical.
- Validation plan: 7 CATR test files per tree, all five suites, one rerank passthrough per Phase 1 trace,
  one headroom scan over five Phase 1 traces. No training evidence is affected or rerun.
