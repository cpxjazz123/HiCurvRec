# Issue #1147 run log

- 2026-12-13: INFRA_MODE = FROZEN (issue is inference-only; no training/Infra authorization).
- Read issue #1147; reused #1146 frozen dump and graph; no re-export.
- Pre-registered centered Borda convention in `CONTRACT.md` before coding:
  positive F_orth promotes, negative demotes, no-edge rows are identity.
- Verified #1146 dump SHA `8f475f4a...` and graph SHA `775f99b7...`; no re-export.
- Computed reciprocal graph: 3,578 edges, 2,052 valid nodes; F_orth scale 1.404318.
- Loaded 24,772 rows / 473,704 real slots / 21,736 fallback slots; 34,710 real
  candidate-edge pairs; 438,994 missing real pairs are neutral.
- Ran observed centered-Borda rerank and 600 degree-matched controls:
  baseline 2,136; observed 2,135; control max 2,140; p 0.08319; margin -5.
  All three gates fail -> `RETRIEVAL_CURVATURE_CLOSED`.
- Ran `python3.10 -m pytest results/research/issue1147/tests -q`: 9 passed;
  log `pytest.log`, exit 0.
- No Stage2/SID/Stage3/Stage4/R2/replay/training; no public Infra changes.
