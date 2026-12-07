# Issue #804 — DRQ-VAE+CL mechanism alignment

## Target

- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq`
- Candidate commit: `8a60a46b0dfbd337ca69360e30fdbb611d32d968`
- Source digest: `a678170c1c98a466e0c74c1b0f355033a68f2f7a6a0b8bc0690dce4697ec93dd`
- Paper: `arXiv:2606.01844v1`, `reprodce_data/md/06_DRQ.md`
- Base: `TIGER_2018_drqk_rq` (unmodified)

## Implementation

- `drqcl.py:28` train-only positive pairs: `seen_history[-1] -> target`.
- `drqcl.py:52` InfoNCE: L2-normalized continuous `z`, temperature `0.1`, diagonal positives,
  self and known-positive negatives masked.
- `drqcl.py:108` Eq. (1) diagnostics: `O_pi`, `K_eff = 1/O_pi`, `sigma2=1.0` (paper does not
  state the perturbation variance).
- `train_rqvae.py`: Stage 1 uses `model(..., continuous=True)` so the RQ stack/STE is absent;
  total loss is `squared L2 + 0.3 * InfoNCE`.
- RQ parameters receive no Stage 1 gradient and are not updated; Stage 2 runs
  `drqk.residual_kmeans_refit` and then exports the checkpoint-consistent SID.
- Fixed constants: `CODEBOOK_NUM=3`, `CODEBOOK_SIZE=(256,256,256)`, `CODEBOOK_DIM=32`,
  `BETA=0.25`, `EPOCHS=1000`, `BATCH_SIZE_PER_RANK=4096`, `LR=1e-3`, `SEED=42`.

## Verification

- Unit tests: `7 passed` (`tests/test_drqcl.py`).
- 1-epoch real-entry smoke:
  - loss `2.85658345`, recon `0.38810945`, InfoNCE `8.22824669`
  - pre-refit raw collision `0.486092` (expected before offline K-Means)
  - post-KMeans raw collision `0.039206`
  - 9,922 extended SIDs; checkpoint reload `differing_items=0`
- Eq. (1) diagnostics on the fitted codebooks: each level uses 256/256 codes;
  `K_eff` ≈ `1.0017 / 1.0002 / 1.0001` at `sigma2=1.0`.
- Alignment: `audit_ten.py` → `ALIGNED (19/19)`, `DRQ-VAE+CL [ALIGNED]`.

## Evidence

- `results/research/issue354/mechanism_evidence/TIGER_2018_drqcl_rq/alignment/8a60a46b0dfbd337ca69360e30fdbb611d32d968__noconfig__issue804.json`
- `results/research/issue804/alignment_metrics.json`
- `results/research/issue804/smoke/reload.json`
- `results/research/issue804/smoke/summary.json`
- `results/research/issue804/smoke.log`

No formal 1000-epoch Stage2 or Stage3 was started, per Issue #804.
