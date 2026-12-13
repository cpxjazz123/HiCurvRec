# Issue #1148 verdict

## Acceptance

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| L1 frozen | Phase-1 encoder/codebook; bitwise token invariant | 0 mismatches vs SID 221404d6; frozen grads None; L1 codebook grad None | `offline_precheck.json`, tests | PASS |
| residual wiring | only L2/L3 on `r=z-q1`; readout reads `r` | `v60_wiring.py`, `train_rqvae.py` | code + tests | PASS |
| per-item target | `beta*(I-P0)[u_i*r_i]`, not constant | rank-32 Delta, zero component means | `shape_mode.py`, tests | PASS |
| signed weights | `exp(clip(F_orth/mean|F_orth|,-3,3))`, no abs | rho(w, degree)=0.050931 | `offline_precheck.json` | PASS |
| zero flow | beta=0/Delta=0/P0 Delta=0/L1=0 | constant-curvature test; P0 8.77e-10; row sum 1.71e-13 | tests + precheck | PASS |
| anti-inert | Delta max >=1e-6; beta-zero <95% | 0.831233; 93.617% | precheck | PASS |
| model files | 4/4 unchanged | 4/4 byte-identical | tests | PASS |
| training | issue forbids training | none run | `RUN_LOG.md` | PASS |
| tests | mechanism tests executed | 8 passed | `tests/pytest_v60.log` | PASS |
| half-split control | implemented deterministic contract | `half_split_components` tested | tests | PASS |

## Root cause / knowledge

- H1 (shared L1 capacity conflict) is supported by archived v51b-v58.
- H2 (structural L1 isolation) is supported by gradient and SID-equality tests.
- H3 (shape mode inert) is refuted: 15 active components, 1,580 active items,
  Delta max 0.831.
- H4 (future `L2|L1`/`full` gain) is UNTESTED; no training is authorized.

## Closing checks

1. Production mechanism code implemented: **YES**.
2. Necessary tests executed: **YES** (8 passed, exit 0).
3. Required training: **NONE**; issue explicitly forbids it.
4. Infra boundary: **FROZEN**; only the new candidate tree and evidence changed.
5. Remaining authorized task: **NONE**; future-run gates are out of scope until
   a separately authorized Stage-2 run.
