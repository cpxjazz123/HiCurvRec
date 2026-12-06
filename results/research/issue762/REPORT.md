# Issue #762 — SDQ-VAE mechanism implementation and alignment

## Verdict

**ALIGNED** — the fixed ARM implements the author's graph-diffusion residual
quantizer, and the real entry smoke + checkpoint reload identity pass. No formal
Stage2/Stage3 training was started.

## Fixed identity

| Item | Value |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq/` |
| Paper | arXiv:2612.01219, `reprodce_data/md/13_SDQ-VAE.md` |
| Author code | `MTandHJ/SDQ` @ `7c1eff47dd398beb2061d56236104bed382adad1` |
| Candidate config | SHA-256 `83c5e0f42a74aab7dd44174bbec9543f278ab4c646cff4d7cd004ff0c71c6418` |
| Candidate source digest | `7f6aebbd9581403af9a9a45c9e08fb461c8edee29a0265f54920b03fb9b84c62` |

## Implementation

| Piece | Location |
|---|---|
| Symmetric local graph | `model/sdq.py::build_knn_graph`, `SDQQuantizer.reset_local_graph`; Stage-1 feature k-NN (`k=5`), self loops, `D^{-1/2} A D^{-1/2}` |
| Diffusion kernel | `model/sdq.py::SDQQuantizer.diffusion_kernel` |
| ODE forward/reverse | `model/sdq.py::SDQQuantizer.solve`, `torchdiffeq.odeint(method="dopri5")` |
| Coarse-to-fine residual cycle | `model/sdq.py::SDQQuantizer.forward` (lines 136–162) |
| Cumulative-estimate loss | `commit(z_hat,z) + beta*commit(z,z_hat)`, averaged over levels; STE at return |
| Sinkhorn last level | `model/sdq.py::SDQQuantizer.match` (training last level; hard `argmin` inference) |
| Trainer item-id batches | `train_rqvae.py` lines 294–300, 338, 360 |
| Deterministic SID export | all 9,922 item ids passed to `get_indices`; checkpoint-bound export |

The graph is built from **Stage-1 sentence_t5 features**, not test interactions;
the alignment graph is an independent small ring graph.

## Alignment evidence

Evidence: `results/research/issue354/mechanism_evidence/TIGER_2018_sdq_rq/alignment/26b7cc654311__83c5e0f42a74__7c1eff47.json`

Generator: `results/research/issue762/alignment.py`; tensors:
`results/research/issue762/alignment.npz`.

14/14 behaviours passed:

| Behaviour | Max abs error |
|---|---:|
| local subgraph + symmetric normalisation | `0.0` |
| `diffusion_kernel` | `0.0` |
| `solve` forward / reverse | `0.0` |
| coarse-to-fine `forward` | `0.0` |
| selected code indices | `0.0` |
| cumulative quantisation loss | `0.0` |
| encoder VJP | `0.0` |
| codebook gradients levels 0/1/2 | `0.0` |
| real model forward/backward | `0.0` |
| real reload indices | `0.0` |

## Real entry smoke and reload

`tools/research/stage2/checks.py::check_entry` ran the real `train_rqvae.py`
entry for one epoch:

| Item | Value |
|---|---|
| Result | **PASS** |
| Collision | `0.042834` |
| Items exported | 9,922 |
| Levels used | 256 / 256 / 256 / 6 |
| Checkpoint SHA-256 | `989142797b4dcab93d25c5a8b8ca2963799003f99bdd3fad0e1bedc839f1b8f9` |
| SID SHA-256 | `8b1b77b30b61196fc3f8251790e224881ec6d6b1607f1d67483b69ac029f6356` |
| Reload | `differing_entries=0`, `differing_items=0` |

The k-means codebook initialization follows the author's trainable path; without
it the one-epoch random codebooks collapsed at level 1 and the smoke correctly
failed the identifier audit. Reload uses the trainer's
`float32_matmul_precision('high')` setting.

## Tests

`python3.9 -m pytest stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq/tests -q`:
**3 passed**.

`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py`:
**SDQ-VAE ALIGNED**, 12/12 mechanisms ALIGNED.
