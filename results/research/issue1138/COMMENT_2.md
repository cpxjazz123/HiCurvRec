> **Correction (2026-12-13, issue #1139):** the `E1 PASS` statement below is
> retracted. The target is not self-contained in git: its base graph and
> issue956 coordinates are host-local/untracked. Clean-checkout target tests now
> skip with the missing filenames; `AUDIT.md`/`WHITEBOX.md` carry the corrected
> receipt.

## Independent whitebox - PASS

`V58Audit3` (independent read-only reviewer) returned **PASS** for E1, M1-M5,
the curvature/residual/heat math, and the no-training boundary. Audit receipt:
`results/research/issue1138/AUDIT.md`.

Disclosed caveats, none blocking:

- `rank_scope_min=2` on 3/4 size>=8 components; node-weighted rank violation is
  `0.0331384 <= 0.05`. Reported in the identity, not hidden.
- The zero-gate identity branch was found missing the M5 disclosure fields; it
  now includes them. The normal target path and target SHA are unchanged.
- The committed identity records both an absolute path and `target_path_rel`;
  tests use neither, they rebuild into `tmp_path`.
- Rebuild uses the canonical frozen behavior graph and the issue956 Phase1
  coordinates, both fixed inputs.

Final local evidence: target 12 passed, full tree 76 passed, model 4/4,
codebook 256/256/256, no Stage2/SID/Stage3/Stage4/R2/training.
