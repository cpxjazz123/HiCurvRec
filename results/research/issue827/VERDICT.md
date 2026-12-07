# Issue #827 verdict

**PASS (Part 1 implementation + diagnosis).** v20 is ported to graphm4 unchanged and the
target is numerically healthy; it is materially different from v11/v5 (as expected for the
v9 branch) and is a valid candidate for a future authorized Stage3.

## C1–C3

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | v20(m4) vs v11/v5/#553: kernel stats, RANK=32 spectrum/effective rank, Procrustes; health verdict | v20 K `[0.890155, 1.110925]` mean `0.997690` enh `46.02%`; v11 `[0.768711, 1.052848]` mean `0.946326` enh `13.16%`; v5 `[0.765273, 1.060543]`; field Pearson/Spearman vs v11 `0.8169/0.8009`; Procrustes vs v11/v5/#553 `0.183102/0.181329/0.341234`; effective rank v20/v11 `24.389/24.091`; top singular values essentially identical | `DIAGNOSIS.md`, `DIAGNOSIS.json` | PASS |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff | 14 identical, `graphcoord.py`+`train_rqvae.py` modified, 6 added; model 4/4 byte-identical | `PROVENANCE.json` | PASS |
| C3 | target + identity + sidecar; full pytest; world_size=4 DDP smoke | target sha `7fbf2a33…`, valid 9,754, 786,506 motif edges; 57 passed; gloo world 4 loss `34.11130952963604` | `BUILD_TARGET.log`, `PYTEST.log`, `DDP_SMOKE.log` | PASS |

## Health verdict

The target is **healthy but distinct**: valid non-collapsed rank-32 spectrum (effective rank
24.389 vs v11 24.091; leading singular value 1.49400 vs 1.49403), positive bounded kernel,
zero-diagonal symmetric adjacency, bitwise zero-curvature branch. It is **not** a v11
reproduction (`Procrustes 0.183`, field Pearson 0.817): the v9 score + `tanh` branch
re-centres the kernel at 1 and narrows the damping. A future Stage3 must be treated as a
fresh mechanism run against v5 2,368 / v11 2,340 / #553 2,313.

## Test correction (transparency)

The first test pass used a non-symmetric cycle for the zero-curvature end-to-end check
(`GM4.build_arrays` requires a symmetric adjacency) and the copied stable-SVD test exposed
that the stable-SVD canonicalisation had not yet been ported into the m4 `graphcoord.py`.
Both were fixed; the target was rebuilt with the stable SVD (sha `df89b2bb…` →
`7fbf2a33…`, kernel stats unchanged) and the full suite rerun green. These are
implementation/test wiring fixes, not mechanism changes.

## Closing checks (§6.4)

1. Production code implemented? **YES** — `geokernel_v20_m4.py`, trainer wiring, target.
2. Required tests executed? **YES** — 57 passed, DDP smoke, red proof.
3. Required training completed? **YES (none required)** — Part 1 forbids training.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE == INTEGRITY_AFTER`.
5. Executable unfinished task remaining? **NO** — the Stage3 decision belongs to the next
   authorization.

## Knowledge increment

H17 **RESOLVED**: v20 on m4 yields a healthy non-collapsed target (valid 9,754, effective
rank 24.389, spectrum preserved), materially different from v11 (Procrustes 0.183). H18
**UNTESTED** (no Stage3).
