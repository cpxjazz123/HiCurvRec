## #1181 repair closeout

- Added the L4 extension before the CLCS cell lock and covered a real-scale
  `5,191/9,922` collision sample; frozen L1/L2, four-code uniqueness and G1=0
  all pass.
- Completion receipt now reads the trainer's `train_start` protocol:
  `world_size=1`, `grad_accum=4`, `global_batch=4096`, plus exact git HEAD.
- `stage2_head.json`/summary use `target.digest` (`92fd...`), not
  `T_kappa_sha256` (`027b...`).
- Annotated the historical #1180 failed run without rewriting metrics.
- Tests: targeted `22 passed`, receipt `4 passed`, full candidate
  `97 passed in 18.34s`.
- No training, Stage2 launch, Stage3/4/R2, replay, rerank or postprocess.
