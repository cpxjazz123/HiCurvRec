# Issue #337 — RUN LOG

## Acceptance list (frozen from the issue body, sha256 cde02f2a62817dea…)

C1. Bind by the R2 files and full hashes the code, checkpoint, exported SID and evaluation artifacts
    of R2 123 (beh_rq/dcb68899, SID a4aae887) and R2 119 (base, SID c2421a21); confirm the same 2018
    directory/splits/the frozen #277 positive/negative populations and prefix definitions; check the
    native/behavior loss and gradient paths, initialization, seed and training config; record the
    non-mechanism differences; if not a single-variable control, present the archived-group
    difference. Reuse a same-protocol behavior-switch ablation if verifiable.
C2. Verify the #308 initial values; compute on the identical per-item positive/negative pairs the
    shared L1 / L1-L2 / full-first-3 proportions, the paired differences and the anchor-level
    intervals; list the never→shared / shared→never / unchanged counts; verify the net change; the
    conditional L2 given the shared L1; the collision/occupancy/frequency separately.
C3. The independent held-out behavior positives as the main conclusion; the training-exposed edges
    separately; the stratification by co-occurrence frequency/degree/direction/direct co-occurrence;
    the coverage and per-stratum differences; frozen rules. The negatives under the established
    legal definition with their unobserved nature stated.
C4. If both checkpoints reload read-only and the spaces are comparable, the pre-quantization encoder
    positive/negative distance distributions and paired changes; missing artifacts/incomparable
    spaces listed as limits.
C5. The archived Stage3 Recall@10 only as background; the prefix change is not the recall cause;
    deliver the identity reconciliation, the scripts, the L1-L3 change table and the conclusion.

## INFRA_MODE

FROZEN: the issue body reads "不重训或改 SID、Sinkhorn 与解码" (analysis-only).

## Training decision

No training: the acceptance is recomputed from the archived checkpoints/SIDs (issue paragraph 1).

## Assets reused

`assets/behavior_graph_2018` (the 2018 training graph, sha256 in its metadata) for the negative
pool and the behavior-edge holdout; the archived SIDs/checkpoints read-only.
