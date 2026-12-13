# Issue #1139 whitebox

## Result

Evidence-chain correction: **PASS**. Mechanism math and target bytes are
unchanged; E1 is now honestly marked host-local.

| item | evidence |
|---|---|
| clean checkout behavior | `12 skipped`; reason names both missing host assets |
| host target tests | `12 passed` |
| host full tree | `76 passed` |
| target SHA | `e49da2f50b9d...` unchanged |
| target digest | `6b9dea94000f...` unchanged |
| model files | 4/4 byte-identical to base |
| codebook | `(256,256,256)` |
| training | not run |

## Portable command

```bash
python3 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v58_formanorth_rq/tests -q
```

Run in the project environment on the host where the two host-local inputs are
present. On a clean checkout without them, the tests skip and print:

```text
host-local assets missing: assets/behavior_graph_2018/forward.npz,
results/research/issue956/graphrecip_k64_base_coords.npz
```

## Corrected receipts

`results/research/issue1138/AUDIT.md` and `WHITEBOX.md` now state E1 is
host-local, not clean-checkout reproducible. `COMMENT_2.md` carries an explicit
correction to the earlier E1 PASS claim.

## Independent audit

`V58Audit3` returned **PASS** on all five #1139 checks: clean-checkout skip,
no false E1 PASS, portable command, identity disclosure, and unchanged target
math. Receipt: `results/research/issue1139/AUDIT_1139.md`.

## Disclosure

| field | value |
|---|---:|
| moved threshold | `1e-8` |
| mean displacement | `0.0229434` |
| beta=0 components | `218 / 235` |
| `rho(beta_C, mean degree_C)` | `0.681123` |
| `rho(t_C, mean degree_C)` | `0.177678` |
| edge-level `rho(Fhat_orth, d_i+d_j)` | `0.0512592` |

The component-level beta/mean-degree correlation is disclosed, not a new gate.
