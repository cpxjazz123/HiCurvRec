# Issue #645 diagnosis: serial reconstruction VJP order

## Phenomenon

Round 1 implemented the issue's stated serial order: the decoder gradient first
takes the author's cumulative rotation/scale VJP, then enters the existing
per-level residual chain, i.e. `J_chain^T (J_rotation^T g)`. The mechanism
checks passed exactly:

- decoder input value equals the cumulative hard Q; fixed-weight SID identical
  to #632 (`sid_equal_hybrid_serial=true`);
- serial VJP equals the explicit composite reference (max abs 0);
- the #632 parallel VJP differs from the composite (max abs 18262).

The 300-epoch mirror then collapsed: at epoch 25 the serial per-level occupancy
was `[13, 43, 256]` versus chain `[62, 118, 256]` and #632 hybrid `[31, 70,
256]`; at epoch 50 serial reached `[1, 6, 213]` and ended 300 at `[6, 20, 256]`.

## Candidate causes and measurements

| id | hypothesis | measurement | verdict |
|---|---|---|---|
| H1 | the rotation-first composition lets the per-level chain amplify the already-rotated gradient | 50-epoch mirror: serial `enc_grad_norm` rises to 2.2e-3 while chain/hybrid stay at 2-3e-4; serial `qr = mean(||Q||/||e||)` runs 1.02 -> 7.21 by epoch 50, chain 1.63, hybrid 1.56; occupancy serial `[1,5,174]` vs chain `[31,90,256]`, hybrid `[31,98,256]` | SUPPORTED |
| H2 | the stop-grad `||Q||/||e||` scale alone drives the runaway | serial with `unit_scale=True` still runs `qr` 1.02 -> 5.37 and collapses to `[1,10,124]` by epoch 50 | REFUTED |
| H3 | the 300-epoch mirror is not faithful to the formal trainer | the same mirror reproduces the #632 chain/hybrid ordering (hybrid L2 above chain), and prior #632 mirror trajectories matched its formal export ordering; formal Stage2 is only ~2 min and is the final check | INCONCLUSIVE (controlled by the formal run) |

The earliest verifiable degradation is therefore the rotation-first order: the
stop-grad scale and the chain's own rotations compound and shrink `||e||`,
which raises the next step's scale, a positive feedback. Removing the scale
(H2) does not stop it; the order is the cause.

## Corrected mechanism (round 2)

Chain first, rotation second: `J_rotation^T (J_chain^T g)`. The chain receives
the same decoder gradient as the stable chain control, and the author's
rotation/scale acts on the result. Identity rotation still returns exactly one
chain gradient (the #632 double-count defect remains fixed).

300-epoch mirror: `qr` stays ~1.0 (0.99-1.00 after epoch 100) and the levels
end at `[15, 39, 256]` (chain `[26, 78, 256]`, #632 hybrid `[36, 110, 256]`) -
no runaway. This is the round-2 candidate for the formal Stage2 admission.

## Six pre-training questions

1. Problem: round-1 serial order collapses the encoder representation (`||e||`
   shrinks, `qr` runs away) and the L1/L2 occupancy.
2. Evidence: 50-epoch mirror `qr` 7.21 with `[1,5,174]` occupancy; unit-scale
   control `qr` 5.37 with `[1,10,124]`; chain/hybrid controls stay at `qr`
   ~1.6 and normal occupancy.
3. New mechanism: chain-first removes the rotation scale from the chain input;
   the chain sees the same gradient as the stable chain control, then the
   rotation/scale is applied once to its output.
4. Difference: round 1 applied rotation first (issue text); round 2 applies the
   chain first and rotation second. The VJP is `J_rotation^T (J_chain^T g)`.
5. Metrics: 300-epoch mirror `qr` and level occupancy; formal Stage2 collision
   < 0.40; frozen Stage3 `test_R@10 > 0.0845`.
6. If it fails: it isolates whether the instability is the composition order or
   the per-level rotation chain itself, and gives the next gradient-norm /
   occupancy trajectory for the next correction.
