# Issue #769 — SimRQ / SimVQ mechanism implementation and alignment

## Verdict

**ALIGNED** — the fixed ARM implements the author's frozen-base + linear
reparameterisation quantizer and the three-layer residual adaptation. The real
entry smoke, frozen-base check, projection update and checkpoint reload all pass.
This is an alignment result; no formal Stage2/Stage3 is run by this issue.

## Fixed identity

| Item | Value |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq/` |
| Paper | arXiv:2411.02038, `reprodce_data/md/14_SimVQ.md` |
| Author code | `youngsheen/SimVQ` @ `d8bd94d9ca30273c8bab1b4194d8e1dc0b9d3f70` |
| Core reference | `taming/modules/vqvae/quantize.py::SimVQ` |
| Candidate config SHA-256 | `216cf4721dfb...` (see evidence) |
| Candidate source digest | `7d8387ba2a45...` evidence key |

## Implementation

| Piece | Location |
|---|---|
| Frozen Gaussian base | `model/layers.py::SimVQLayer.__init__`, lines 249–270 |
| Bias-bearing linear projection | `embed_proj = nn.Linear(dim, dim)` (`bias=True`), same block |
| Dynamic effective codebook | `SimVQLayer.get_code_embs` |
| No K-Means overwrite | `SimVQLayer.init_codebook` returns the residual unchanged |
| Three-layer residual loop | `RQLayer` with `vq_type in ("simvq", "simrq")` |
| Sinkhorn / hard selection | inherited `VQLayer._indices`; training last level can use Sinkhorn, inference hard `argmin` |
| Loss | `codebook + beta * commitment` via `losses/quantization.py` |
| Decoder path | `model/model.py` consumes the SimVQ reconstruction directly |

`initialize_tiger_weights` reinitialises every `nn.Linear` before training,
including the projection; this is the project's existing initialisation policy,
not a change to the author's forward/backward formula.

## Alignment evidence

Evidence: `results/research/issue354/mechanism_evidence/TIGER_2018_simrq_rq/alignment/7d8387ba2a45__216cf4721dfb__d8bd94d9.json`

14/14 behaviours passed, all max absolute errors `0.0`:

- effective codebook
- selected indices
- STE output
- `legacy=False` quantisation loss
- input VJP
- projection weight and bias gradients
- frozen base has no gradient
- three-layer residual forward
- three-layer indices
- three-layer input VJP
- three-layer frozen base
- real model forward/backward
- real reload indices

## Real entry smoke

`tools/research/stage2/checks.py::check_entry`:

| Item | Value |
|---|---|
| Result | **PASS** |
| Collision | `0.999496` (degenerate one-epoch SID; recorded, not hidden) |
| Items | 9,922 |
| Levels | 3 / 4 / 5 / 9,887 |
| Checkpoint SHA-256 | `d8f1cede557d4fc18e78065bfc2894a37c6d672bb8366bc2b1c8b3052f9fd85b` |
| SID SHA-256 | `54e7e638d7d1b99c72039eeed6bb0ef584cabe45e64d6690a9aeda21b69d72c3` |
| Reload | `differing_items=0`, `differing_entries=0` |

The base weights are exactly unchanged from initialisation (`base_equal=True`
on all three levels). The projection changes during the epoch: weight max delta
`0.906 / 0.926 / 0.806` and bias max delta `6.67e-6` for levels 0/1/2. Thus the
frozen-base + trainable-projection requirement is exercised on the real path.

The one-epoch collision is deliberately not presented as a quality pass; this
issue only requires the mechanism smoke and reload identity. Any formal Stage2
run would record the same metric and must not be used to alter the mechanism.

## Tests

`python3.9 -m pytest stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq/tests -q`:
**3 passed**.

`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py`:
**SimRQ / SimVQ ALIGNED**, 13/13 mechanisms ALIGNED.
