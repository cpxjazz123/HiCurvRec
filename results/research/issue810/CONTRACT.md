# Issue #810 contract (Part 1 only; training forbidden)

Arm: `TIGER_2018_graphrecip_geokernel_v17_rq`. Locked baseline HEAD: `b98f454123ed49d7d6b109a1fb7739b9afdf80dc`.

## Scope

FROZEN mode: only the mechanism files of the candidate tree and the issue-810 evidence change. The kernel must remain
a pure analytic function of the frozen `graphrecip` calibration (`issue729/motif_recip_mixed_coords.npz`), with
`c` and `g` from that calibration only. **No Stage2, SID export/admission, Stage3 or Stage4 runs in this issue.**

## Machine-checkable acceptance

| # | Requirement | Evidence |
|---|---|---|
| 1 | White-box v17 vs v16 / v9 / #729 / v15 diagnosis on graphrecip plus graphwedge/graphm3/graphm4 fidelity, with kernel distribution, enhanced share, Pearson/Spearman and Procrustes | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `DIAGNOSIS.log` |
| 2 | Baseline SHA, copy manifest with per-file SHA-256, mechanism diff, frozen-input SHA; `source_matches_baseline`; `model/*.py` zero diff; sidecar uses `path`/`sha256`/`content_digest` | `PROVENANCE.json`, `PROVENANCE.log` |
| 3 | Analytic v17 formula (no lookup), pure manifold `c`, exact zero-curvature degeneration, bounded/positive kernel | `geokernel_v17_recip.py`, tests |
| 4 | Full candidate pytest green (including same-degree topology control) | `PYTEST.log` (59 passed) |
| 5 | Real `world_size=4` DDP smoke | `DDP_SMOKE.log` |
| 6 | TDD red proof: v16 implementation violates the v17 specs | `red_proof.py`, `RED_PROOF.log` |
| 7 | Target `graphrecip_geokernel_v17_coords.npz` + identity + `target_identity.json` built, hash-bound, kernel distribution recorded | `BUILD_TARGET.log`, `TARGET_COMPARE.json` |
| 8 | No training launched | `PROGRESS.json`, this contract |

## Kernel specification

For edge-block distances `b_k`, frozen block scales `s_k`, curvatures `c` and gain `g`:

- `rho = negmass/A_ref`, `gate = 1 - exp(-max(rho-1,0)^2)`, `negmass = Σ(-c)_+ / Σ|c|`
- `alpha = clip(rho·exp(-(rho-1)^2), 0, 1)` — exact 0 on all-positive curvature, exact 1 on the wedge calibration,
  `7.65e-8` on graphrecip
- `abs_weight = 2(1-gate)`, `norm_weight = 0.5(1-gate)`, `local_weight = 0.2 + 0.8·gate`
- signed local block weights `c/Σ|c|`
- `z = abs_weight·s_abs + norm_weight·s_global + local_weight·s_local`
- `amp = (1-gate)·f_bal + gate·tanh(z)`, `f_bal = cap·u/(cap+|u|)`, `cap = 0.40509366091111926 / g`
- `m = (1-alpha)·amp + alpha·clip(-0.2781295756934051 + 0.26995379986688933·z, -4.513937995365573, 0.505098691380538)`
- `K = exp(g·min(1, ‖c‖/C_ref)·m)`, symmetric on the undirected weighted adjacency, self-loops removed

At graphrecip (`alpha≈0`, `norm_weight≈0`, `abs_weight≈0`, `local_weight≈1`) this is `K = exp(g·tanh(s_local))`,
the pure signed-curvature contrast; on graphwedge/graphm3/graphm4 (`gate=0`) it is the v16 formula.
