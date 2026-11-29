## #312 — acceptance frozen; two aux-weight arms with the frozen reference labels

Mechanism as specified: original Stage2 training + an independent auxiliary L2-prediction branch
conditioned on the target's true L1 (frozen reference SID `a4aae887…`, no backprop), CE over legal
L2 codes only, aux head training-only, gradient to the shared encoder. Two arms (curvature-weighted
vs co-occurrence-weighted, distribution-matched within co-occurrence strength × local structure ×
target L1) share everything else. Zero-coefficient reproduction, shape/label/candidate checks and the
curvature perturbation test gate the runs; after training: held-out aux L2 metrics, a fixed-protocol
SID-predictability probe, P/N/C via the #277 evaluator. Stage3 is out of scope (SIDs without a bound
Stage3 record marked untested). Body sha `6af10268…`.
