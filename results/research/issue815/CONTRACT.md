# Issue #815 contract (Part 1: diagnosis + mechanism; training forbidden)

Arm: `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq`.
Baseline HEAD: `d2232b893eb9f6e52a0934a73abc68bb464fc4fe`.
Issue body sha256: `bf95e9f67bd105d231720f9293355ace4a5807192706d73c8442324837fd86e8`.

## Scope and INFRA_MODE

`FROZEN`: only the candidate tree's mechanism files, its mechanism tests and the issue-815
evidence change. Public infra (`tools/iteration/`, `tools/research/stage2/`, Stage3 entry,
`assets/`) is reused by hash, never modified. **No Stage2 training, SID export/admission,
Stage3, Stage4 or R2 upload in this issue** (issue text: "严禁运行 Stage2 正式训练、SID
导出/准入、Stage3、Stage4 或 R2 上传").

## Root cause addressed

`v17` (#812) removed the `0.5·s_global` stabiliser and lost 114 stage3 hits
(`2,234 -> 2,120`) while conditional SID enrichment dropped `2.3989 -> 0.9941` bits.
Root cause: the unsigned global term is a necessary prefix-structure stabiliser on
`graphrecip`; `v17`'s gated `norm_weight = 0.5(1-gate) = 7.29e-9` removed it together with
the `v16` asymmetric blend. `v18` must keep the Gaussian `alpha` (removing the 7.5% blend)
but restore `norm_weight = 0.5` as a constant.

## Kernel specification

For edge-block distances `b_k`, frozen block scales `s_k`, curvatures `c`, gain `g`:

- `rho = negmass/A_ref`, `A_ref = 0.14184212840073654`, `negmass = Σ(-c)_+ / Σ|c|`
- `gate = 1 - exp(-max(rho-1,0)^2)`
- `alpha = clip(rho·exp(-(rho-1)^2), 0, 1)`
- `abs_weight = 2(1-gate)`; **`norm_weight = 0.5` (constant)**; `local_weight = 0.2 + 0.8·gate`
- signed local block weights `c/Σ|c|`
- `z = abs_weight·s_abs + norm_weight·s_global + local_weight·s_local`
- `amp = (1-gate)·f_bal + gate·tanh(z)`, `f_bal = cap·u/(cap+|u|)`, `cap = 0.40509366091111926/g`,
  `u = (z - q50(z))/robust_scale(z)`
- `m = (1-alpha)·amp + alpha·clip(-0.2781295756934051 + 0.26995379986688933·z, -4.513937995365573, 0.505098691380538)`
- `K = exp(g·min(1, ‖c‖/C_ref)·m)`, symmetrised on the undirected weighted adjacency, self-loops removed

At `graphrecip` (`alpha = 7.65e-8`, `gate ≈ 1`) this is the restored `v9` field
`0.5·s_global + s_local`; on `graphwedge`/`graphm3`/`graphm4` (`gate = 0`) it is the frozen
`v11`/`v13` formula.

## Falsifiable predictions (measured in `DIAGNOSIS.md`)

| prediction | threshold | measured |
|---|---|---|
| `graphrecip` vs `v9` target | Procrustes < 0.01, Pearson > 0.9999 | 2.15e-8, 1.0000 |
| `graphrecip` vs `v16` target | Procrustes < 0.01 | 0.00748 |
| `graphrecip` vs `v17` / #729 target | materially different | 0.8193 / 0.8250 |
| `graphwedge` vs `v11` target | Procrustes < 0.05 | 0.04347 |
| `graphm3` vs `v13` target | Procrustes < 0.05 | 0.00814 |
| `graphm4` vs `v11` target | Procrustes < 0.05 | 0.04252 |
| zero curvature / zero gain | `K ≡ 1` and target bitwise `GR.build_arrays` | tests |
| continuity `c→0`, `g→0+` | max deviation bounded by `exp(g·max|m|)-1` | tests |
| structure | `K>0`, `(out-out.T).nnz == 0`, stored CSR order | tests |

## Acceptance checklist (machine-checkable)

| # | requirement | evidence |
|---|---|---|
| C1 | quantitative `v18` vs `v17`/`v16`/`v9` and `v11`/`v13` kernel + RANK=32 Procrustes diagnosis | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `DIAGNOSIS.log` |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff | `PROVENANCE.json`, `PROVENANCE.log` |
| C3 | target + identity + `target_identity.json`, hash-bound, distribution recorded | `BUILD_TARGET.log`, `TARGET_COMPARE.json` |
| C4 | full candidate pytest green | `PYTEST.log` (59 passed) |
| C5 | real `world_size=4` DDP smoke | `DDP_SMOKE.log` |
| C6 | TDD red proof against `v17` | `RED_PROOF.log` |
| C7 | no training launched | `PROGRESS.json`, this contract |
