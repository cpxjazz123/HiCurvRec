## #1165 closeout (tracker remains open)

The v61 valid-negative review is complete:

- classification `V61_PREFIX_LEAK` / `NEGATIVE_VALID`;
- G1 exact (`0/9,922`), G2 `1.0/1.0/0.006189`;
- Stage3 L1 `9,411`, L2 `2,645`, L3 `2,478`, full `1,636`, R@10 `.066042`;
- corrections: actual source includes `53ab`/`0307`, not a byte-exact `a41d` lock; hypothesis formula is signed `exp(-eta*kappa)`; KMeans `random_state` and collapse ratio are `NOT_AVAILABLE`; Stage3 status `compile=true` vs trainer `compile=false` is documented;
- v61 is stopped; no rerun, tuning, Stage3 rerank, Stage4/R2.

Per issue rule this tracker remains **OPEN** pending a new Stage-2-only hypothesis
that explains the frozen-L1/L2 L3-target first-hop collapse.
