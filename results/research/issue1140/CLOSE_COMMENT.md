Closed with a **NEGATIVE** result.

- Stage2: single card, 1000 epochs, global 4096, collision `0.0460593`;
  occupancy L1 `253/153`, L2 `256/279`, L3 `256/108`.
- Stage3: 150 epochs count-only; full `1,708` vs Phase 1 `2,136` (-428);
  L1 `9,074`, L2 `2,658`, L3 `2,141`.
- `L2|L1 0.292925`; `L3|L2 0.805493`.
- Primary gate `full > 2,136` failed; m3 gate B not opened.
- `stage2_changed=0`; no Stage4/R2/replay/multi-seed/tuning.
- H1 rejected; next step moves to operator/loss side, not another curvature
  formula or higher beta.
