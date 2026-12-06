# Issue #750 — GHRQ-VAE mechanism implementation and alignment

## Verdict

**ALIGNED** — the fixed ARM `stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq/`
implements the paper's Poincaré residual aggregation, block-level d-HSTE and
gradient routing, and the executable 1-epoch entry smoke and checkpoint reload
identity pass.

Formal Stage2 and Stage3 were **not** started; issue #750 explicitly forbids them.

## Reference identity

| Item | Value |
|---|---|
| Paper | `arXiv:2609.26342v2`, `reprodce_data/md/12_GeometryAwareHyperbolicRQVAE.md` |
| Author code | `Sland0r/GHRQ-VAE` @ `58b7d1ca018d97ac7cf75febb8c10c3a4e4cc7aa` |
| Core reference | `reprodce_data/code/GHRQ-VAE/academicodec/quantization/core_vq.py` |
| Recommended flags | `--new_method --hste_riemannian --block_hste_pt --gradient_correction`, `c=1.0` |

## Implementation

| Piece | Location |
|---|---|
| Poincaré maps / projection / distances | `model/ghrq.py` (`exp_map0`, `log_map0`, `project`, `mobius_add`, `pairwise_hyperbolic_distance_sq`) |
| Reverse-nested HRA | `GHRQResidualVectorQuantizer.forward`: residual is `project(mobius_add(-q, residual, c))`; aggregate starts at the last code and wraps `reversed(q[:-1])` |
| Gradient correction | residual detached after each update when `gradient_correction=True` |
| Single block d-HSTE | one `HyperbolicSTE.apply(r0, aggregate, c, True)` at the end of the residual stack |
| Per-level losses | `GHRQCodebook.forward` returns `(commitment, codebook)`; `losses/quantization.py` applies `codebook + beta * commitment` and averages levels |
| Hard selection | geodesic `argmin` in both forward and `get_indices` |
| Model path | `model/model.py`: tangent → `exp_map0` → GHRQ → `log_map0` → decoder |
| SID chunk weighting | trainer `chunk_loss_share(loss, chunk_items, epoch_items)` |

The author's optional `encoder_scale` auto-calibration was left at the reference
default (`1.0`, no scaling); the comparison uses the same tangent input.

## Alignment evidence

Evidence: `results/research/issue354/mechanism_evidence/TIGER_2018_geohrq_rq/alignment/0c5d56cab2a3__e1bc5d9f45d3__58b7d1ca.json`

Comparison generator: `results/research/issue750/alignment.py`
Compared tensors: `results/research/issue750/alignment.npz`

17 behaviours, all `passed=true`:

| Behaviour | Max abs error |
|---|---:|
| `exp_map0`, `log_map0`, `project` | `0.0` |
| Poincaré roundtrip | `1.57e-5` |
| HRA + block-HSTE forward (same input/weights/upstream) | `0.0` |
| Hard geodesic selection | `0.0` |
| Per-level quantization loss | `0.0` |
| Encoder VJP through block d-HSTE | `0.0` |
| Codebook gradients (levels 0/1/2) | `0.0` |
| Reverse-nested HRA | `0.0` |
| Naive left-associated HRA differs | `1.92e-3` |
| Direct `HyperbolicSTE` VJP | `0.0` |

The reference comparison loads the author `core_vq.py` at the pinned commit;
every evidence artifact is a `reprodce_data` file with a recorded SHA-256.

## Real entry smoke

`tools/research/stage2/checks.py::check_entry` ran the real `train_rqvae.py`
entry for one epoch:

- result: **PASS**
- collision: `0.036888`
- exported SID: 9,922 items, 4 columns; `item_sids.json` and
  `sids_for_hgrec.npy` are byte-identical under the same export
- checkpoint: `results/stage2_RQ-VAE/_conformance/TIGER_2018_geohrq_rq/rqvae_best.pth`
  SHA-256 `5363e0e19b74a92b9a23882c63c1fa25cc6923aae96b3bb2ac1b7d76293f2d8a`
- metrics stream: `Epoch 1/1`, finite loss

Reload verification (`results/research/issue750/SMOKE.json`):

| Check | Value |
|---|---|
| items | 9,922 |
| differing entries | **0** |
| differing items | **0** |
| raw unique | 9,556 |
| precision | `torch.set_float32_matmul_precision('high')` (the trainer's setting) |

The precision setting matters: without it, 29 near-tie item indices flip on
reload. The trainer calls `set_seed`, which sets `high`; the reload check
reproduces that setting before `get_indices`.

## Tests

`python3.9 -m pytest stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq/tests -q`:
**9 passed** (GHRQ maps, reverse HRA, d-HSTE VJP, forward/backward, reload, and
chunk weighting).

`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py`:
**GHRQ-VAE ALIGNED**, and the audit reports 11/11 mechanisms ALIGNED.
