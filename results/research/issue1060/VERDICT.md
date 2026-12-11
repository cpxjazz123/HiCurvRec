# Issue #1060 verdict — v25 pilot implementation

## Acceptance

| requirement | actual | evidence | verdict |
|---|---|---|---|
| only recip pilot tree created | 1 tree, base copy only | `TREE_MANIFEST.json` | PASS |
| copy source is the Euclidean recip base | exact base path | `TREE_MANIFEST.json` | PASS |
| `model/*.py` 4/4 | all 4 identical | `TREE_MANIFEST.json` | PASS |
| frozen targets unchanged | base target sha unchanged | `TREE_MANIFEST.json` | PASS |
| zero curvature returns Phase 1 bitwise | test + identity OFF | `test_v25_zero_target_recip.py` | PASS |
| local edges stay `K=1` | explicit invariant | `test_v25_edgeweight_recip.py` | PASS |
| long-range weights positive/bounded/symmetric/zero-diagonal | explicit invariants | `test_v25_edgeweight_recip.py` | PASS |
| gradcheck | kernel torch gradcheck | `test_v25_edgeweight_recip.py` | PASS |
| partition deterministic | repeated calls equal | `test_v25_edgeweight_recip.py` | PASS |
| no motif branch/lookup | source scan + test | `test_v25_edgeweight_recip.py` | PASS |
| single card CUDA | CUDA_OK | `smoke/cuda.log` | PASS |
| DDP world=4 | DDP_OK | `smoke/ddp.log` | PASS |
| full candidate suite | 82 passed | `tests/pytest.log` | PASS |
| no Stage2/SID/Stage3/Stage4 | no such run | this report | PASS |

## Boundary

Only the new candidate tree and this evidence directory were added. Public
runtime, model files, frozen targets and Stage3 entry were not modified.

## Next

A separate execution issue may run the recip pilot once. Result must be read by
L1/L2/L3 layer hits; L1 recovery is the primary success signal and the v24
`L2|L1`/`L3|L2` advantage is the secondary one.


ON target digest: `e7480c27cedb54fff9e4b8008a6aa6f7fa0ec0dd2abc012c0e7e7b6eeaea36eb` (live weighted motif builder; differs from the binarised v24-style target `7ec0952a...` and from frozen `49c1d01c...`).
