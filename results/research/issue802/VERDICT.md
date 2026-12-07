# Issue #802 verdict — K_geo v14 on graphrecip, implementation complete, training not run

**INFRA_MODE = FROZEN.** No other tree, no `model/*.py`, no frozen protocol change. No Stage2
training, SID export/admission, Stage3, Stage4 or R2 upload.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | four-motif diagnosis: kernel distributions, enhanced_share, rank-32 Procrustes; wedge and m3 `< 0.05`; recip leaves the collapse | `DIAGNOSIS.md/.json`: wedge Procrustes `2.24e-10` (field identical to v11), m3 `0.00814`, m4 `0.04252`; recip enhanced `0.0193 → 0.4902`, median K `0.7771 → 0.9875`, Procrustes vs v13 `0.05238` | **PASS** |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff, frozen inputs, sidecar keys | `PROVENANCE.json`: 14 identical / 2 modified / 0 missing; `model/*.py` 4/4 byte-equal; frozen hashes match; sidecar `path`/`sha256`/`content_digest` | **PASS** |
| C3 | target + identity + sidecar; full pytest; real `world_size=4` DDP smoke | target sha `61032662…`, digest `3a2289a1…`, 2,052 valid, kernel `[0.6391, 1.3081]` mean `0.9652`; `57 passed in 8.03s`; `DDP_OK world=4` | **PASS** |
| C4 | no training; evidence in `results/research/issue802/`; issue closed | this directory; no `_runs`, SID, Stage3 logs | **PASS** |

## Result

`COMPLETED` as a Part-1 implementation. One analytic kernel now serves all four motifs:
`alpha = rho·exp(1−rho)` with `rho = negative_mass / A_ref` (0 at all-positive curvature, exactly 1 at
the wedge calibration, `0.07502` at the reciprocal calibration), and the balanced branch consumes the
median-centred score. graphwedge reproduces v11 bit-for-bit; graphm3 stays within `0.00814` of v13;
graphm4 within `0.04252` of v11; graphrecip's field moves from `98.07%` damped (enhanced `1.93%`,
mean `0.7194`) to enhanced `49.02%`, median `0.9875`, mean `0.9652`, with `median |log K|` down 41%
and a materially new target (Procrustes vs v13 `0.05238`).

No new fitted constant was introduced: `A_ref`, the wedge gain, the v11 envelope and the v13 score are
the frozen values; the median and IQR are batch statistics the kernel already used. `H4` (recall
effect) stays `OPEN` for the authorised run — the target changed, but whether the restored balance
recovers the graphrecip gate can only be measured by Stage2/3.
