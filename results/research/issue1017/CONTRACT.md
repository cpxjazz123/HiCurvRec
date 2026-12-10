# Issue #1017 contract (Phase 3 first-segment repair, no training)

Scope: repair only the recip same-target `g>0` construction and extend the
capacity-aware L1 guard coverage. `model/*.py`, mechanism constants, frozen
inputs and the Phase 1 `g=0` targets are not changed.

Acceptance checklist (frozen from the issue body):
1. recip `g>0` yields a deterministic rank-32 target, or is explicitly
   `unsupported` with a four-motif Phase 3 plan.
2. All five candidates keep `g=0` bitwise equal to their Phase 1 targets
   including `content_digest`.
3. The capacity-aware L1 guard runs in all five candidates (or N/A recorded).
4. Unit tests, four-rank CPU gloo DDP smoke and single-card CUDA smoke pass.
5. No training, no Stage2/SID export/admission, no Stage3/Stage4.
6. `model/*.py` zero diff; no mechanism/hyperparameter/protocol changes.

INFRA_MODE: FROZEN. The issue only repairs the existing candidate mechanism and
tests; no infrastructure may be added.
