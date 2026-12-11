# Stage2 determinism infrastructure (Issue #983)

Shared launcher for any `stage2_RQ-VAE/reproduce/<ARM>` or calibration tree. It
does not train a formal model; pass a diagnostic `--epochs` (default 10).

```bash
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
  tools/mcp_shared/determinism/run_det.py \
  --tree stage2_RQ-VAE/reproduce/TIGER_2018_simcit_rq \
  --seed 42 --epochs 10 --out results/research/issue983/phaseA_arm_r1
```

What the launcher guarantees:

- sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP/OPENBLAS/MKL_NUM_THREADS=1` and
  `PYTHONHASHSEED=SEED` **before** torch is imported;
- seeds Python/NumPy/Torch/CUDA, enables strict deterministic algorithms, TF32
  off, cuDNN deterministic, matmul precision `highest`;
- patches `sklearn.cluster.KMeans` to `random_state=seed, n_init=1,
  algorithm="lloyd"` inside `threadpoolctl.threadpool_limits(1)`;
- captures the first DataLoader batch and the parameter hash before the first
  optimizer step; hashes the epoch-loss stream and the exported SID;
- calls the ARM's `main()` with `EPOCHS=N` and redirects result paths to `--out`.

`DETERMINISM_TEMPLATE.md` is copied into a mechanism Issue before a formal run.
A formal authorization must be preceded by a Phase A comparison with
`first_batch_sha`, `init_sha`, `epoch_loss_sha` and `sid_sha` all equal.

## ARM Phase A checklist (Issue #986)

| ARM | Phase A |
|---|---|
| lamia, flexcode, prq, pat, card, simcit, rot2, qinco3, hgrec3, drqk, guided, r3, cost3, quasid2, grit3 | PASS (4/4 fields) |
| grisrq | INHERENT/EXCEPTION (graph/anchor init span; do not authorize formal run) |

Legacy formal results already archived before this integration are marked
`legacy: non-deterministic`; they are not re-run or re-scored.
