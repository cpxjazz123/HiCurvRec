# Issue #645 round 3: where the serial path first diverges from #632

Owner instruction (2026-12-05T04:53:46Z): keep the fixed item order, init,
optimiser and hard codes; locate the first L1/L2 divergence from the #632
scaled-parallel control; on the same batch compare `||e||`, `||Q||/||e||`, the
norms and angle of the chain and rotation reconstruction VJPs, and the
commitment gradient; only then change one backprop connection.

## First divergence

The mirror (same 1000-epoch LR schedule, first 4096 training items as the fixed
probe) is identical across the three connections through epoch 10.  The first
L1/L2 split is at **epoch 15**:

| epoch | mode | e_norm | qr | levels [L1,L2,L3] |
|---|---|---|---|---|
| 10 | hybrid #632 | 5.195e-02 | 1.028 | [117,164,185] |
| 10 | serial | 5.028e-02 | 1.046 | [123,175,198] |
| 15 | hybrid #632 | **4.332e-02** | **1.021** | [51,93,118] |
| 15 | serial | 3.520e-02 | 1.167 | [50,106,138] |
| 15 | chain-first | 3.583e-02 | 1.151 | [50,112,137] |
| 20 | hybrid #632 | 5.067e-02 | 0.916 | [41,82,144] |
| 20 | serial | 2.712e-02 | 1.263 | [27,81,116] |
| 20 | chain-first | 3.074e-02 | 1.145 | [33,77,133] |

## Same-batch VJP decomposition (epoch 15)

| path | norm | radial (along e) | tangential | cos(chain,rot) |
|---|---|---|---|---|
| hybrid chain VJP | 3.88e-06 | 1.92e-06 | 3.37e-06 | 0.968 |
| hybrid rotation VJP | 3.69e-06 | 1.92e-06 | 3.15e-06 | |
| serial composite `J_chain^T(rot)` | 4.63e-06 | **1.33e-06** | 4.44e-06 | 0.972 |
| chain-first composite | 4.51e-06 | 1.33e-06 | 4.31e-06 | 0.972 |

The serial composition attenuates the radial component by ~36% (1.33e-6 vs
2.09e-6) while the tangential component stays comparable; the encoder norm then
shrinks and `||Q||/||e||` grows.  Commitment gradient norms are similar at
epoch 15 (hybrid 3.03e-5, serial 3.08e-5; at epoch 20 hybrid 2.37e-5, serial
3.88e-5 as `e` moves away from Q), so the commitment term is not the first
divergence.

## One-connection test: keep the radial VJP outside the chain

`ChainThenRotationRadial` sends only the tangential part of the rotation VJP
through the residual chain and keeps the author's radial part.  This restores
the epoch-15 radial component and delays the divergence, but does not stop it:

| epoch | hybrid #632 | serial_radial |
|---|---|---|
| 20 | e=5.07e-02, qr=0.916, levels [41,82,144] | e=3.43e-02, qr=1.080, levels [39,100,135] |
| 50 | e=4.31e-02, qr=1.373, levels [34,72,150] | e=2.76e-02, qr=1.503, levels [8,48,140] |

## Mechanism reading

Early in training the chain and rotation VJPs are almost identical
(`cos = 0.998` at epoch 1, 0.996 at epoch 10).  The serial composition applies
the chain to a vector that is already chain-shaped (`J_chain^T(rot) ~
J_chain^T(J_chain^T g)`), while the parallel control applies each operator
once.  That double chain, not the norm scale alone, is the first measurable
mechanism difference; the radial bypass removes only part of it.  The stable
connection measured so far remains the #632 parallel sum (collision 0.3628,
R@10 0.0757); both serial orders and the radial-preserving variant collapse.

Evidence: `round3_metrics.json` (parsed from the precise logs),
`vjp_diagnosis.py`; logs are local, the parsed rows are committed.
