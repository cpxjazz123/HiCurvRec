# Issue #798 — MME-SID (MM-RQ-VAE) mechanism alignment

## Target

- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq`
- Candidate commit: `66b270ec5025dc7bc178368212bd72cceb333c9f`
- Config: `config/train_config.json` SHA-256 `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- Paper: `arXiv:2509.02017v1`
- Official code: `Applied-Machine-Learning-Lab/MME-SID@691b4604d548be8de4ce6f98626ce62a58480591`
- Source digest: `ca8140002438482fbee3f8a2ef83fe94aefa74398569d1fac39ef624a0d94acf`

## Implementation

- `mme_sid.py:42` Gaussian kernel with tllib's running `sigma^2 = alpha * mean ||x_i-x_j||^2`.
- `mme_sid.py:87` MK-MMD with tllib's non-linear index matrix and `+2/(n-1)` correction.
- `mme_sid.py:106` InfoNCE: L2-normalised cosine logits / `0.1`, diagonal positives, in-batch negatives.
- `mme_sid.py:120` total objective:
  `recon * (MK-MMD(main_out, x) + MK-MMD(collab_out, y)) + 1.0 * (rq_loss + collab_rq_loss) + 0.01 * InfoNCE(x_q, y_q)`.
- `mme_sid.py:185` sample-count chunk share.
- `model/model.py:18` dual-branch RQ-VAE; only the semantic branch exports SIDs.
- `train_rqvae.py:263` loads `results/research/issue354/collab_354.npz` (64-d), aligns rows by item id.
- `train_rqvae.py:362` computes the two-branch objective; `train_rqvae.py:379` weights each chunk by its sample count.
- `train_rqvae.py:438`/`:497` export and reload the semantic SID.

## Adaptation

The paper uses collaborative + textual + visual modalities. This project has no image
modality. The minimal two-modality adaptation uses the Stage-1 sentence-T5 embedding
as the main branch and the frozen 64-d collaborative feature as the auxiliary branch.
The auxiliary branch participates only in MK-MMD and InfoNCE; it never exports SIDs.
Both branches keep the frozen Euclidean RQ-VAE recipe, K-Means initialisation,
last-level Sinkhorn during training, and hard argmin at inference.

## Alignment results

| Behaviour | Max abs error | Threshold | Result |
|---|---:|---:|---|
| MK-MMD forward/backward | `1.21e-08` | `1e-6` | PASS |
| InfoNCE forward/backward | `0.0` | `1e-7` | PASS |
| Dual-branch RQ forward | `1.19e-07` | `1e-6` | PASS |
| Total loss + all parameter gradients | `4.47e-08` | `2e-5` | PASS |
| Sample-weighted chunk share | `0.0` | `1e-12` | PASS |
| 1-epoch real-entry smoke | finite loss, 9,922 SID | — | PASS |
| Checkpoint reload | `differing_items=0` | `0` | PASS |

The 1-epoch smoke used the real trainer entry with `EPOCHS=1` and wrote under
`results/research/issue798/smoke/`. Its raw collision is `0.951320` after one epoch;
that is an experiment record, not an alignment criterion. No formal Stage2 or Stage3
was started.

## Evidence and audit

- Evidence: `results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq/alignment/66b270ec5025dc7bc178368212bd72cceb333c9f__00ed04f4b50e__issue798.json`
- Metrics: `results/research/issue798/alignment_metrics.json`
- Smoke: `results/research/issue798/smoke.log`, `smoke/reload.json`
- `audit_ten.py`: `ALIGNED (18/18)` including `MME-SID [ALIGNED]`.

## Verdict

`ALIGNED`. Per the skill, the mechanism alignment task is complete; formal Stage2,
Stage3 and Recall@10 are not acceptance prerequisites.
