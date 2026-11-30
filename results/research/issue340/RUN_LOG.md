# Issue #340 — RUN LOG

## Acceptance list (frozen from the issue body, sha256 412cf760b480b80b…)

C1. The sole mechanism: keep the native + branch positives; only change which training positive anchors
    receive the same-L1/diff-L2 hard negatives. The frozen 2018 training graph as the only topology
    source; the #338 directed closed-triangle definition labels the anchors/targets. The candidate
    allocates the fixed share to the triangle positive targets; the matched control the same share to
    the legal non-triangle positives. The same anchor/positive stream, the same regular negative pool
    and sampling for the other positions. The hard-negative eligibility under the frozen reference
    SID (same L1, different L2, the anchor and all known behaviour positive edges excluded; the
    unobserved only a legal proxy). The positives/total batch/hard count/regular negatives/loss
    coefficients/training order fixed.
C2. Stage2 both arms seed 42, 1000 epochs; the admitted SIDs by the frozen 2018 Stage3 protocol
    (seed 42). Reuse exact matches. The pre-training checks: the real code path, no leakage, the
    mechanism switch, the per-item positive consistency, the actual hard-negative counts/matching,
    the gradients, the controlled intervention. The reload: the SID hash, the activation, the
    ablation, the non-degeneracy, the #277 P/N/C and the layer sharing.
C3. The primary: the overall Recall@10, the candidate vs the matched control, the user-paired 95 % CI
    lower > 0. The mechanism metric: the closed-triangle test subgroup, the both-true-L1 samples'
    correct L2 survival; the paired CI and coverage; also the whole triangle subgroup's stepwise
    survival and the net hits; the disjoint topology reconciliation to the overall Recall@10.
C4. The step beams, predictions, configs, the checkpoint/SID bindings archived; distinguish the
    implementation, the actual activation and the downstream effects; close by the evidence.

## INFRA_MODE

FROZEN: the issue body defines the mechanism and reuses the framework; no new public infra.

## Training decision

The issue requires Stage2 (1000 epochs) + Stage3 for both arms (the acceptance is the downstream
Recall@10). Both dispatched via stage2_start/stage3_start.

## Runs

| arm | Stage2 | collision | Stage3 | R@10 |
|---|---|---|---|---|
| hardT (candidate) | stage2_ad6cf8fc08f44262aca9d3812e49d471 | 0.052913 | beh_rq-style Nov-30-2026_14-03-16 | 0.094623 |
| hardC (control) | stage2_4ef9375e1c054275bf1c083e09039b45 | 0.050191 | Nov-30-2026_14-17-55 | 0.095067 |

## R2 archive (§6b)

The DDP Stage3 runs lack decode_trace.npz: the existing producer assumes the single-file
predictions/rank0.jsonl and refuses the four per-rank shards (broadcast 24772 vs 6193). Per §6b
the two runs are NOT uploaded; the four other pieces exist locally, the trace gap is recorded here
and in the issue comment. This is an existing-tool limitation, not a fabricated archive.

## R2 archive (updated)

r2:genrec/132/ (hardT), r2:genrec/133/ (hardC) — the fixed-beam test-only re-evaluations with
the decode traces (rank_mismatches 0). The original DDP-eval generations remain local (their
traces could not be reproduced before the tie-break fix).
