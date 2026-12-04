# Issue #602 verdict - IsoCurvAssignRQ

## Result: gate A FAIL, gate B not started

| metric | candidate | #579 reference | delta |
|---|---:|---:|---:|
| hits@10 | 2,355 | 2,610 | -255 |
| R@10 | 0.095067 | 0.105361 | -1.029 pp |
| SID collision | 0.063999 | - | passed |
| Stage4 | PASS | - | archive_ready=true |

- Implemented `IsoReadout` (orthogonal parametrization, scalar gain) and
  vectorised constant-curvature product assignment, with exact zero-curvature
  degeneration and block-scale normalisation.
- First Stage2 attempt exposed a scale bug (collision 0.573); the corrected
  block-norm scale produced collision 0.063999 and passed the SID gate.
- Stage3 was one frozen run (150 epochs, seed 42, beam 20) with same-run trace;
  R@10 `0.095067`, 2,355 hits, below the 2,481 gate.
- Gate B `graphm3` was not started because gate A failed.
- Stage4 audit PASS and R2 archive `r2:genrec/300/` completed.

## Knowledge increment
The isometry removes the readout shortcut and restores SID occupancy, but
constant-curvature product assignment does not improve next-item ranking; the
loss is concentrated in L1 survival. This rules out the hypothesis that
orthogonalising the readout alone closes the #579 gap under this protocol.
