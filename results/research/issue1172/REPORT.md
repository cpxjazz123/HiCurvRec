# Issue #1172 - v63 tracker and Stage3 SHA closure

## Fixed

- `results/research/issue1171/TOOL_CHAINS.json` now records the actual
  `stage3_T5Train/train_HG-Rec.py` SHA:
  `80bf54f1e165b6dc872dc62388e656240448ca282ae599ce6971c12042104f24`.
- It also records the beam-search SHA
  `e4a788da135f0836de2297642b4e8e6c9aa733f4802140449514255f10e38449`.
- The trainer SHA equals `test_final.stage3_trainer_sha256` from the v62 run.

## Still open

No v63 Stage-2-only hypothesis satisfying `V63_GATE.md` exists yet. The
required causal account, explicit operator, bitwise OFF path, Stage3 falsifier
and single-run protocol are not submitted.

## Boundary

No training, rerun, tuning, threshold scan, Stage3 rerank/postprocess, Stage4
or R2. v62 remains frozen. This tracker remains **OPEN**.
