# Issue #645 contract - round 2

## Mechanism

In-place in `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq`. The decoder still
receives the cumulative hard Q. The reconstruction gradient is routed through
`ChainThenRotation`:

```
forward value:  Q
backward VJP:   J_rotation^T (J_chain^T g)
```

`J_chain` is the existing per-level residual chain (the same VJP that the
chain-control `decoder(Q)` receives), and `J_rotation` is the author's
cumulative rotation/scale from `get_very_efficient_rotation` +
`forward(rot=True)` (SHA `99104924`), evaluated with the real encoder vector
and the stop-grad hard Q. When the rotation is the identity the encoder
receives exactly one chain gradient (the #632 double-count defect is fixed).

## Root cause addressed

Round 1 (the issue's stated rotation-first order `J_chain^T (J_rotation^T g)`)
made the per-level chain consume the already-rotated gradient. The stop-grad
scale `||Q||/||e||` and the chain's per-level rotations compounded; `||e||`
shrank, `qr` ran 1.0 -> 7.2 in 50 mirror epochs, and the L1/L2 occupancy fell
to `[1, 5, 174]`. Dropping the scale (`unit_scale=True`) still collapsed
(`qr` 5.37, `[1,10,124]`), so the order, not the scale, is the driver.

Chain-first keeps the chain on the stable chain-control gradient; the rotation
is applied once to the chain's output. 300-epoch mirror: `qr` stays ~1.0 and
occupancy ends at `[15,39,256]` (chain `[26,78,256]`, #632 `[36,110,256]`),
without the runaway.

## Falsifiable predictions

| prediction | check |
|---|---|
| decoder value and fixed-weight SID are identical to #632 | `short_control.json`: `sid_equal_hybrid_serial`, `decoder_value_max_abs_hybrid_vs_serial == 0` |
| VJP equals `J_rotation^T (J_chain^T g)` | `tests/test_serial_rotation.py::test_reconstruction_vjp_is_chain_then_rotation` max abs 0 |
| identity rotation returns one chain gradient | `tests/test_serial_rotation.py::test_identity_rotation_does_not_double_the_chain_gradient` |
| no mirror runaway | 300-epoch reverse trajectory `qr` in [0.99, 1.01] after epoch 100 |
| admission | formal Stage2 1000 epochs, seed 42, collision < 0.40 |
| acceptance | frozen Stage3 trainer `a0780aa6`, world 1, batch 4096, 150 epochs, beam 20: `test_R@10 > 0.0845` |

## Notes on the issue text

The issue's short-control sentence names `J_chain^T (J_rotation^T g)` as the
expected VJP. Round 1 implemented exactly that and measured the collapse above,
so per the issue's "坍缩时必须修正机制" clause this round reverses the
composition order. The final acceptance (R@10) and the mechanism-effectiveness
checks are unchanged; the deviation and its evidence are recorded in
`DIAGNOSIS.md` and the issue comment.
