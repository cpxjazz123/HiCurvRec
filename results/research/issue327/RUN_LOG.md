# Issue #327 — RUN_LOG

## Freeze (2026-11-30)

* issue: #327; body sha (see ISSUE_BODY.md); replicate #324's sibS vs sibC under a pre-registered
  common Stage2 **seed 43** (the item order, pair order, init); the only between-arm difference =
  #324's negative eligibility (negatives_sibling vs negatives_control), no in-pool ordering.
* Probe protocol (frozen, identical to #324): the fixed lightweight probe (h(encoder anchor) ⊕
  e(L1) → L2), trained on the train transitions with the arm's own SID labels (AdamW 1e-3, batch
  4096, 10 epochs, seed 42 for the probe), evaluated on the held-out valid given the true L1.
* Acceptance: the paired (same user) MRR gain sibS2 − sibC2, 95 % CI lower bound > 0; P/N/C via
  #277; report the two-seed direction comparison; the new SIDs untested for real decoding; no
  Stage3.
