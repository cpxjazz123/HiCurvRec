# Issue #805 verdict — K_geo v15 on graphrecip, implementation complete, training not run

**INFRA_MODE = FROZEN.** No other tree, no `model/*.py`, no frozen protocol change. No Stage2
training, SID export/admission, Stage3, Stage4 or R2 upload.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | four-motif diagnosis: kernel distributions, ordering correlations, rank-32 Procrustes; wedge/m3/m4 `< 0.05`; recip ordering aligned with v9 | `DIAGNOSIS.md/.json`: wedge `0.04347`, m3 `0.00814`, m4 `0.04252`; recip Pearson vs v9 `-0.0684`, Spearman `+0.0071`, Procrustes vs v14 `0.48379`, vs v9 `0.72863` | **PASS** |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff, frozen inputs, sidecar keys | `PROVENANCE.json`: 14 identical / 2 modified / 0 missing; `model/*.py` 4/4 byte-equal; frozen hashes match; sidecar `path`/`sha256`/`content_digest` + signed-weight fields | **PASS** |
| C3 | target + identity + sidecar; full pytest; real `world_size=4` DDP smoke | target sha `cb0b1963…`, digest `bf098055…`, 2,052 valid, kernel `[0.6186, 1.3412]` mean `0.9818`; `59 passed in 79.26s`; `DDP_OK world=4` | **PASS** |
| C4 | no training; evidence in `results/research/issue805/`; issue closed | this directory; no `_runs`, SID, Stage3 logs | **PASS** |

## Result

`COMPLETED` as a Part-1 implementation. The v14 framework is preserved; the only change is the local
curvature term: signed block weights `w_k = c_k/Σ|c|` and a parameter-free gate
`lw(rho) = 0.2 + 0.8(1 − exp(−max(rho−1,0)²))` that is exactly zero at the three reference calibrations
and open at graphrecip. All fidelity bars hold (wedge `0.04347`, m3 `0.00814`, m4 `0.04252`); the
reciprocal field's ordering no longer inverts v9 (Pearson `−0.6884 → −0.0684`, Spearman `−0.6024 →
+0.0071`) and its target moves materially (Procrustes vs v14 `0.48379`), while the kernel stays
balanced (enhanced `49.39%`, median `0.9891`) and full-rank (`31.9472`).

No new fitted constant: `A_ref`, the wedge gain, the v11 envelope, the v14 regime weight and score are
frozen; the gate and the median/IQR are deterministic functions of the calibration. `H4` (Stage3
effect) stays `OPEN` for the authorised run.
