# Issue #860 REPORT — open-source reproduction guide

## 1. Inputs

results/research/issue859/FINAL_AUDIT_INDEX.json (five arm identities and 55 deliverable hashes),
the issue855/857/858/859 verification scripts, and the frozen Stage2/3 entry points.

## 2. Output

REPRODUCE_GUIDE_V23.md, in seven sections: environment; frozen arms table; model zero-diff check;
single-operator verification; authorised full rerun templates; expected results; and a
machine-readable `REPRODUCE-MANIFEST` comment (paths + arm mapping) for the validator.

## 3. Validation

test_reproduce_guide.py checks the manifest paths, the arm names against the index, every 12-char
SHA token (must be one of the arms' Git/SID/target/checkpoint prefixes), the frozen hyperparameters
(per-rank 1024, global 4096, 1000 epochs, seed 42, 150 epochs, beam 20, collision < 0.4), the
expected hits, and every backticked repository path. 5 passed.

## 4. Verdict

An external reviewer can verify the entire series read-only and has exact, grounded commands for an
authorised rerun.
