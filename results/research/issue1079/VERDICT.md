# Issue #1079 verdict - COMPLETE

- `g=0` and `c=0, gain=0.1` both reproduce Phase-1 bitwise, residual zero, `target_digest == frozen_digest`.
- `c=0` identity separates requested gain (`0.1`) from effective gain (`0.0`).
- ON still differs and has a nonzero residual.
- 77 candidate tests pass; model 4/4 unchanged.
- #1078 decision criterion corrected in a comment; its result remains NEGATIVE_STOP because full 2,092 < 2,136.
