# Issue #1153 run contract - v60e Stage2/3

## Frozen identity and deviation

- Issue target lock: `8b17b75e5d`.
- Actual source snapshot: commit `bdd0299653` (logging-only fix removing undefined
  `BEHAVIOR_*`/`pair_dataset` fields from `train_start`; mechanism math and
  `model/*.py` unchanged). Snapshot source SHA-256
  `486e7791d548415e610044d9e51a17e0a7ed966a6dad16cc084b2b4e85a72f4c`;
  source digest `6716c019...`.
- Stage2 run: `stage2_87a13b832eca4cce953802efa8f08898`,
  SID SHA `dc17d011...`, collision `0.069744`.
- Stage3: single card, 150 epochs, seed 42, beam 20, COUNT_ONLY=1.

## Protocol facts

- Stage2 completed 1000 epochs, exit 0; log reports one rank and
  `batch_size_per_rank=4096`, global 4096. The issue text's `1024×4` wording is
  not what the locked trainer implements; this deviation is recorded.
- Collapse gate was observed every epoch; minimum ratio `0.911995`, final
  `0.914736`, threshold `0.7`; no COLLAPSE.
- Stage3 final test counts `L1/L2/L3/full` via `GENREC_COUNT_ONLY=1`; no trace,
  prediction, replay, or Stage3 rerank.

## Decision

Compare Stage3 `test_final` layer hits with Phase 1:
`L1=11,604`, `L2|L1=0.3216`, `L3|L2=0.7471`, `full=2,136`.
