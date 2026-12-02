# Issue #454 diagnosis

## Observation

Stage3 generated SID tokens 0..K-1; the frozen artifact and an already-run
Stage3 prediction file used SID digits 1..K. Merge required exact equality and
rejected every prediction (`SID_MISMATCH`).

## Competing explanations

| ID | Explanation | Status | Evidence |
|---|---|---|---|
| H1 | Two legal SID encodings (raw zero-based vs token `+1`) were conflated | RESOLVED | issue text; `tools/stage4/audit.py` prior code compared `str(raw)` |
| H2 | The prediction run used the wrong SID file | REFUTED | checkpoint/SID sha checks pass; only digit offset differs |
| H3 | Merge should rewrite historical predictions | REFUTED | issue requires old predictions remain untouched |

## Fix

- `stage3_T5Train/sid_namespace.py` is the single codec:
  `token = raw + 1`, `raw = token - 1`; canonical `sid_namespace="token(raw+1)"`.
- Stage3 export writes token namespace and records it.
- `decode_trace`, `merge_existing_trace`, and `tools/stage4/audit.py` accept both
  namespaces explicitly, convert raw predictions, and record inputs/outputs.
- Wrong item, wrong SID hash, wrong checkpoint, rank drift and namespace drift
  fail closed.

## Evidence

- `python3 -m pytest results/research/issue454/tests/test_sid_namespace.py -q` -> 6 passed
- `python3 -m pytest results/research/issue415/tests/test_merge.py -q` -> 5 passed
- `python3 -m pytest tools/stage4/tests/test_audit.py -q` -> passed (see run log)
- R2 archives `189`/`190`/`191` retain their original raw-zero predictions.
