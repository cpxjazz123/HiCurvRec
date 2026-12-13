# Issue #1151 diagnosis - live target and collapse

## Phenomenon

v60c's precheck used frozen Phase-1 residual `r0`, but `train_rqvae.py` built
`Delta` from the live residual. If the encoder collapses `r -> 0`, the head can
predict its bias and the auxiliary Huber loss goes to zero without learning a
curvature direction. This is a mechanism-level trivial solution.

## Hypotheses

| id | explanation | status |
|---|---|---|
| H1 | The live-target construction permits r→0 collapse while the loss decreases. | SUPPORTED: code path at `train_rqvae.py`; frozen target now external |
| H2 | An external frozen Delta removes the moving-target coupling. | SUPPORTED: `frozen_delta.npz` SHA; target requires_grad false across two optimizer steps |
| H3 | The frozen target has a useful non-contraction direction. | SUPPORTED: cos=-0.717 (<0.9), non-absorbable 0.9357 |
| H4 | Future Stage-2 recall improves. | UNTESTED (training forbidden) |

## Direction result

`cos(grad_r L_aux, -r) = -0.717233`; non-absorbable first 4096 = 0.935740,
1024 valid = 0.903233; `P0` float64 9.18e-19. Collapse threshold:
`0.7 * mean||r0|| = 0.096239`.
