# Issue #1087 layered diagnosis

## What improved

The v26 two-scale L1 prior transferred to m4: L1 survived rose from 10,360 to
11,667 (+1,307) and L2 from 3,345 to 3,615 (+270).  This is consistent with H2:
the L1 prior is portable and mainly preserves/raises the early prefix.

## What failed

The L3 curvature-neighbourhood bias did not transfer.  L3 survived fell from
2,527 to 2,473 (-54), L3|L2 fell from 0.7555 to 0.6841 (-0.0714), and full fell
from 2,021 to 1,970 (-51).  The loss is concentrated at the L2→L3 conditional
transition, not at L1.

## Hypothesis status

| id | status | evidence |
|---|---|---|
| H1 (recipe transfers) | REFUTED | full 1,970 <= 2,021 |
| H0 (recip-specific) | SUPPORTED | m4 negative with the same recipe |
| H2 (L1 is portable; L3 is the failure) | SUPPORTED | L1/L2 gains, L3\\|L2 loss |

## Decision

Stop m4.  Do not implement wedge/ffl/m3.  Any next attempt must target the
L2→L3 conditional transition; simply adding another curvature bias is not
supported by this result.
