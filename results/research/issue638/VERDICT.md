# Issue #638 verdict

`REFUTED (gate A)`: `2,344` hits (`R@10=0.0946230`), 137 below gate A and 107 below Euclidean #501. The mechanism is active — kappa learned `+0.002654` with finite gradient — but the learned positive curvature shifts the loss toward L2/L3 (L3 `885`, L2 `7,425`) and destroys L1 (`12,829`) and full-SID (`1,289`). It is a valid differentiable geometry implementation, not a winning curvature evolution.

- Stage2 collision `0.047672`; SID gate pass (quant_error 0.0803, effective_rank 5.80).
- Stage3 `2,344`; Stage4 PASS; R2 `r2:genrec/340/`.
- Paired: #501 `-107`, #612 `-167`, #579 `-266`, #604 `-267`.
