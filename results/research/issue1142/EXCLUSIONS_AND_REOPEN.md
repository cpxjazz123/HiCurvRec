# Issue #1142 - excluded mechanisms and reopening gates

## Frozen / excluded

The following are frozen under the current fixed reciprocal graph. They must
not be re-run as another formula variant, another seed, or another target
perturbation.

1. **Target-side curvature rewrites of the RQ-VAE prefix** - v51b through v58.
   Every executed variant is below Phase 1: full `1,708–2,013` vs `2,136`, and
   L1 `8,589–10,605` vs `11,604`. The `full ≈ 0.15×L1` slope means these are
   primarily L1 losses, not a late-layer effect.
2. **Uncalibrated proxy L1 re-partition** - v59. The diagnostic has M1 (ICM vs
   pair-swap protocol) and M2 (centers derived from the Phase 1 L1 partition).
   It cannot support either a positive claim or a definitive negative claim.
3. **Custom `2-T` / heat-kernel `(t,beta)` target families** - v55/v56 and the
   closed curvature target path. They are not Forman-Ricci and are not reopened
   under this line.
4. **More beta/top-k/gain/weight sweeps** - none are allowed by the frozen
   policy; the negative results are not a tuning invitation.

## Zero-training prerequisites for reopening the L1 path

A future L1 issue may reopen only after all of the following are true **before
training**:

1. **M1 removed.** The exact solver (pair swap or ICM) is written in the
   protocol, implemented byte-for-byte, hashed, and the run uses that solver.
   No post-hoc protocol substitution.
2. **M2 removed.** The cost model/codebook is independent of the Phase 1 L1
   partition. Use an early-split encoder/codebook or fixed external anchors;
   evaluate on disjoint items. Record split, hashes, and item counts.
3. **Degree-matched null pre-registered.** Report the true curvature cut, a
   global weight permutation, and a within-degree-stratum permutation with
   fixed seeds. The curvature advantage must be positive against the maximum
   control, with a permutation p-value < 0.05 (or a pre-registered CI excluding
   zero).
4. **Stability window.** Reassignment must be in `[0.03, 0.10]`; moved-set
   Jaccard against both controls must be `<= 0.8`. Outside the window, stop.
5. **No tuning and one run.** If the zero-training diagnostic passes, a new
   issue must still authorize the single Stage2/Stage3 run; this issue does not.

If these cannot be met, the L1 prefix path stays closed.

## Transition conditions (outside the RQ-VAE prefix path)

A new mechanism may move outside the prefix path only with a separate contract
and owner authorization:

- **graph-construction input side**: change how item edges/weights are formed
  or fed to the encoder, with a new data contract and no reuse of the v59
  residual code;
- **retrieval-time reranking**: use graph curvature at inference only, with a
  frozen SID and a separately specified reranker; no Stage2 target changes;
- **new representation**: a different tokenizer or prefix objective, with its
  own baseline and admission tests.

These are scope authorizations, not approvals to train. Each requires a new
issue with a machine-checkable contract and a pre-registered comparison.

## Explicitly not authorized here

No Stage2/SID/Stage3/Stage4, no new training directory, no hyperparameter scan,
no repeated seed, no replay, and no reinterpretation of v59 as a positive
result.
