# Issue #1103 — v40 capacity cancellation review

## Status

- v40 Stage2 completed: `stage2_f69fc37c970947efb1c748681f2c5b36`; collision
  `0.0330579`; L1 unique `471/512`; L1 guard `k=512` OK (`l1_norm=0.0801`);
  export differing 0; L2/L3 occupancy recorded.
- v40 Stage3 was started then terminated by owner; no final `test_final.json`,
  no full/layer_hits conclusion.
- **Hard constraint: codebooks are fixed at 256/256/256.** L1=512 violates the
  current protocol, so v40 Stage2 is **INVALID as 5/5 evidence** and must not be
  reused as positive or negative.

## Audit

| item | finding |
|---|---|
| v40 L1 capacity | 512, not the fixed 256 |
| v40 Stage2 | complete but protocol-invalid for current 5/5 |
| v40 Stage3 | terminated; no final test |
| edge-weight positives | 0/5 |
| capacity direction | invalid; cannot count |
| valid 5/5 positives | **0/5** |

Process defect: a HOLD/CANCELLED issue must not launch Stage2/Stage3; Stage2-only
is not evidence, and a terminated Stage3 cannot be reused. Any future run needs a
new authorization issue.

## Decision

1. Codebooks are permanently fixed at **256/256/256**.
2. Capacity direction (512/1024/2048 or any size variant) is permanently closed.
3. v40 Stage2/Stage3 is historical only; do not rerun Stage3.
4. 5/5 campaign is paused. The next attempt must be a **different non-parameter
   high-level hypothesis** (inter-level coupling, graph construction, target
   structure, etc.), with a new first-stage implementation and white-box review.
5. If no such hypothesis is proposed, terminate and archive the 5/5 campaign.
