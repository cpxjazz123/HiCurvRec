# Issue #808 verdict — K_geo v16 on graphrecip, implementation complete, training not run

**INFRA_MODE = FROZEN.** No other tree, no `model/*.py`, no frozen protocol change. No Stage2
training, SID export/admission, Stage3, Stage4 or R2 upload.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | diagnosis: v16 vs v9/v15 (recip), v13 (m3), v11 (wedge/m4): kernel distributions, Pearson/Spearman, rank-32 Procrustes; wedge/m3/m4 `< 0.05`; recip Pearson `> 0.90`, Procrustes vs v9 `< 0.15` | `DIAGNOSIS.md/.json`: wedge `0.04347`, m3 `0.00814`, m4 `0.04252`; recip Pearson **0.9999**, Spearman **1.0000**, Procrustes vs v9 **0.00748**, vs v15 `0.72883` | **PASS** |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff, frozen inputs, sidecar keys | `PROVENANCE.json`: 14 identical / 2 modified / 0 missing; `model/*.py` 4/4 byte-equal; frozen hashes match; sidecar `path`/`sha256`/`content_digest` + gated-weight fields | **PASS** |
| C3 | target + identity + sidecar; full pytest; real `world_size=4` DDP smoke | target sha `b70ebfa1…`, digest `9b7ceede…`, 2,052 valid, kernel `[0.5940, 1.5692]` mean `1.0570`; `58 passed in 7.29s`; `DDP_OK world=4` | **PASS** |
| C4 | no training; evidence in `results/research/issue808/`; issue closed | this directory; no `_runs`, SID, Stage3 logs | **PASS** |

## Result

`COMPLETED` as a Part-1 implementation. The v15 kernel gains the gated `s_abs` weight
`2.0(1−gate)` and the gated balanced amplitude `(1−gate) f_bal + gate tanh(z)`, with the same
parameter-free gate on `rho`. At graphrecip `z` reduces to the v9 score and the field reaches the v9
kernel (Pearson `0.9999`, Spearman `1.0`, max per-edge `|ΔK| 0.0412`); the built target's Procrustes
vs v9 is `0.00748 < 0.15` while vs v15 it is `0.72883`. The three reference motifs are untouched
(gate exactly 0): wedge `0.04347`, m3 `0.00814`, m4 `0.04252`, all `< 0.05`.

No new fitted constant: `A_ref`, the wedge gain, the v11 envelope, the v14 regime weight and the v15
gate/score are frozen values. `H4` (whether the v9-equivalent field recovers the reciprocal Stage3
gate) stays `OPEN` for the authorised run.
