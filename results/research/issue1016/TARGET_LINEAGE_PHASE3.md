# Issue #1016 target lineage diagnosis (Phase 2 v23 vs Phase 1)

All five Phase 2 v23 targets differ from the Phase 1 targets in file sha and `content_digest`.

| motif | Phase 1 sha | Phase 2 sha | same digest | valid P1/P2 | effective rank P1 -> P2 | Procrustes residual | shared rows |
|---|---|---|---|---|---|---|---|
| wedge | 2b11bac62046 | 59a717cc079a | False | 9913/9913 | 31.71 -> 31.87 | 1.0364 | 9913 |
| m4 | adda84ae5a0f | 7fbf2a332130 | False | 9755/9754 | 31.42 -> 31.42 | 0.2561 | 9754 |
| m3 | 25cc820cd78e | d9ae32121a5c | False | 7852/7852 | 31.95 -> 31.95 | 0.4323 | 7852 |
| recip_k64 | e0bb9189e6db | e662d6d174a6 | False | 2052/2052 | 31.83 -> 31.86 | 0.9352 | 2052 |
| ffl | 35653c734110 | e2db5b2807ce | False | 7432/6883 | 31.95 -> 31.97 | 1.3260 | 6883 |

## What the numbers say

- Effective rank is essentially unchanged (31.4-32.0); the targets are not lower-dimensional, they are rotated/re-weighted coordinate systems.
- Procrustes residual is computed after the optimal orthogonal rotation on shared valid rows, normalized by the Phase 2 norm. Values 0.26 (m4) to 1.33 (ffl) mean the two coordinate systems are not the same operator up to rotation; ffl also has a different valid row count (7432 vs 6883), i.e. a different target support.
- wedge/m4/m3 have the same valid counts, so their difference is a re-weighting/rotation of the same support. recip_k64 has the same valid count (2052) but a different k64 target construction. ffl has both a different support and a different (directed vs undirected) lineage.

## Consequence for Phase 2 verdicts

- wedge (+47) and m4 (+75) are positive despite a target difference; the delta is not a pure mechanism effect.
- m3 (-12) is close enough to zero that the target difference can plausibly explain it; it cannot be called a mechanism loss without a same-target run.
- recip (-351) and ffl (-123) are confounded by the largest lineage differences (k64 base vs v23 recip; undirected Phase 1 vs directed v23 ffl); Phase 2 cannot attribute them to the mechanism.

## Same-target implementation plan (pending)

The zero-gain path of a same-target candidate must return the **frozen Phase 1 arrays** (including `content_digest`) rather than rebuilding them: the archived targets were produced by an earlier builder/SVD state and current `build_arrays` does not reproduce their digest bitwise (verified for wedge: 5447ae66 vs frozen 4f60717c). The planned candidate therefore:

1. copies the Phase 1 baseline tree and its motif builder;
2. adds the v23 kernel module with a frozen-target loader on the `g=0` branch (arrays and digest returned verbatim);
3. for `g>0`, applies the v23 kernel to the same motif adjacency, keeping the Phase 1 target construction/lineage;
4. adds the zero-curvature, gradcheck, mutation, DDP and CUDA tests required by the issue.

## Implementation status (completed)

Five same-target candidates were created from the Phase 1 baselines:
`TIGER_2018_<motif>_geokernel_phase3_sametarget_rq` for wedge/m4/m3/recip/ffl.
Each tree keeps the Phase 1 motif builder and `model/*.py` byte-identical, adds the
v23 kernel module with a frozen-target `g=0` branch, and wires the g=0 target plus
global-4096 accumulation into the trainer.

- `g=0` returns the frozen Phase 1 arrays and `content_digest` verbatim; tests
  compare all keys and the digest to the frozen files.
- `g>0` applies the v23 kernel for wedge/m4/m3/ffl (bounded, positive, finite).
- recip `g>0` is **fail-closed**: the Phase 1 k64 graph does not converge ARPACK
  at rank 32 on this lineage (10001 iterations, 31/32 vectors). The test records
  the refusal; no target is fabricated.
- Full candidate test suites: wedge 40, m4 42, m3 45, recip 54, ffl 40 passed;
  four-rank gloo DDP smoke and single-card CUDA smoke pass for all five.
- Capacity-aware L1 guard is present in the recip baseline (`test_l1_guard_capacity.py`)
  and passed there; the other Phase 1 baselines do not carry that module (N/A).

Evidence: `PROVENANCE.json`, `pytest_*.log`, `ddp_*.log`, `cuda_*.log`, and the
five candidate trees. No Stage2/SID/Stage3/Stage4 was run.
