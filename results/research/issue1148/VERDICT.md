# Issue #1148 verdict

## Acceptance

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| L1 frozen | Phase-1 encoder/codebook, bitwise token invariant | frozen params no grad; L1 tokens unchanged after step | `tests/test_v60_shape.py` | PASS |
| residual wiring | only L2/L3 on `r=z-q1`; readout reads `r` | `v60_wiring.py`, `train_rqvae.py` | code + tests | PASS |
| zero flow | beta=0/Delta=0/P0 Delta=0/L1=0 | constant-curvature test; real zero-mode 1.39e-17; Laplacian row sum 9.77e-15 | `offline_precheck.json` | PASS |
| degree gate | abs rho <= 0.3 | 0.05126 | `offline_precheck.json` | PASS |
| anti-inert | Delta max >=1e-6; beta-zero <95% | 0.63301; 93.62% | `offline_precheck.json` | PASS |
| model files | 4/4 unchanged | 4/4 byte-identical | `tests/test_v60_shape.py` | PASS |
| training | issue forbids training | none run | `RUN_LOG.md` | PASS |
| tests | mechanism tests executed | 6 passed | `tests/pytest_v60.log` | PASS |

## Root cause / knowledge

- H1 (shared L1 capacity conflict) is supported by the archived v51b-v58
  slope; H2 (structural L1 isolation) is supported by the gradient/token tests.
- H3 (shape mode inert) is refuted: 15 nonzero components and Delta max 0.633.
- H4 (future `L2|L1`/`full` improvement) is UNTESTED; no training is authorized.

## Closing checks

1. Production mechanism code implemented: **YES** (`shape_mode.py`,
   `v60_wiring.py`, `train_rqvae.py` wiring).
2. Necessary tests executed: **YES** (6 passed, exit 0).
3. Required training: **NONE**; issue explicitly forbids it.
4. Infra boundary: **FROZEN**; only the new candidate tree and evidence changed.
5. Remaining authorized task: **NONE** for this issue; future-run gates are
   explicitly out of scope until a separately authorized Stage-2 run.
