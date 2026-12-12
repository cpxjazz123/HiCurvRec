# Issue #1121 whitebox review

## Verdict: PASS (first stage only)

| requirement | result | evidence |
|---|---|---|
| zero-mode weight exactly 1 | PASS | `zero_weight_min=zero_weight_max=1.0` |
| zero mode count equals 235 components | PASS | `zero_modes=235` |
| nonzero mode count | PASS | `nonzero_modes=1817` |
| active top-64 all nonzero | PASS | `selected_nonzero=64`; `lambda_nonzero_min=0.010254` |
| nonzero weights positive/finite/`<1` | PASS | range `0.2418468753..0.9927487260` |
| heat time affects nonzero part | PASS | `test_heat_time_changes_nonzero_part_but_not_zero_modes` |
| `H_t` symmetric/PSD | PASS | `test_zero_modes_have_unit_weight_and_nonzero_modes_are_filtered` |
| zero gate Phase 1 bitwise | PASS | `test_zero_gate_is_bitwise_phase1` |
| target SHA/digest | PASS | `7a469de9...` / `2bb1a119...` |
| rank 32 / valid 2052 | PASS | target SVD rank 32; `valid` 2052 |
| model 4/4 unchanged | PASS | model hashes equal frozen base |
| codebook 256 | PASS | `CODEBOOK_SIZE=(256,256,256)` |
| A/L bytes unchanged | PASS | graph SHA `21307d05...` equals frozen identity |
| source scan no W⊙K/old components | PASS | `test_source_scan_has_no_wk_or_graph_construction` |
| full tree tests | PASS | `69 passed` |
| no training | PASS | no Stage2/SID/Stage3/Stage4/R2 invocation |

## Design note

The active 32-dim target uses the top-64 **nonzero** modes. Zero modes are
explicitly retained in the full `H_t` with unit weight, but are not active
target columns; otherwise the top-64 selection would again be all zero modes
(the exact v49 failure). This is the minimal interpretation of #1121's
"zero modes retain 1 / nonzero modes filtered".

No mechanism defect found for the first stage.
