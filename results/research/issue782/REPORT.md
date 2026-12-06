# Issue #782 — HyperVQ mechanism implementation and paper alignment

## Verdict

**ALIGNED (paper path).** The candidate implements the closed forms of
arXiv:2403.13015 §3.1/§4 and Algorithm 1; the independent paper reference and
the fixed-noise Gumbel comparison pass on forward values, total loss and the
gradients of `a_k`, `r_k` and the encoder input. The one-epoch real entry runs,
exports a deterministic SID, and the checkpoint re-export has
`differing_items = 0`.

This is an implementation/alignment issue only. No formal Stage2 or Stage3 was
started, as required.

## Implementation map

| Paper requirement | Code |
|---|---|
| `exp_0^c` / `log_0^c` (Eq. 1–2) | `model/hypervq.py:37` (`exp_map_zero`, `log_map_zero`) |
| Möbius addition for Eq. 6 | `model/hypervq.py:61` (`mobius_add`) |
| Safe projection (Eq. 8) | `model/hypervq.py:72` (`safe_project`) |
| Unidirectional MLR Eq. 4–6 incl. closed-form hyperplane distance | `model/hypervq.py:83` (`unidirectional_mlr_logits`) |
| Gumbel-Softmax hard / ST formula | `model/hypervq.py:114` (`gumbel_softmax_st`) |
| `(a_k, r_k)`, eval argmax, `z_q = r_k [a_k]` (Eq. 9) | `model/hypervq.py:130` (`HyperVQLayer.forward`) |
| KMeans → `(r_k, a_k)` initialisation | `model/hypervq.py:177` (`init_codebook`) |
| 3-level residual loop | `model/layers.py:290` (`RQLayer` `hypervq` branch) |
| Sample-weighted single-card chunks | `train_rqvae.py:226` (`chunk_loss_share`) |
| Frozen config selector | config `VQ_TYPE=hypervq`, all other values unchanged |

The paper does not publish temperature values; the implementation uses fixed
`tau = 1.0`, so no temperature was tuned. The KMeans initialisation is the
adaptation for a 3-level RQ stack (it sets `r_k = ||centre_k||`,
`a_k = centre_k/||centre_k||` so Eq. 9 reproduces the centroid); this is recorded
in the evidence `runtime_note`.

## Numeric/gradient evidence

Independent scalar implementations of Eq. (1)–(9) in
`tests/test_hypervq_reference.py`; fixed Gumbel noise is injected so the
comparison is reproducible.

| Behaviour | Max abs error | Threshold |
|---|---:|---:|
| Poincaré exp / safe projection | `4.60e-8` | `1e-6` |
| Representative `q_k = exp_0(r_k[a_k])` | `0.0` | `1e-9` |
| Known hyperplane distance (`p=0`, `a=e1`) | `1.11e-16` | `1e-12` |
| MLR logits | `0.0` | `1e-9` |
| Representative point on its hyperplane | `0.0` | `1e-12` |
| `z_q` with fixed Gumbel noise | `0.0` | `1e-9` |
| Total codebook + β·commitment loss | `0.0` | `1e-9` |
| Gradients `∂L/∂x`, `∂L/∂a`, `∂L/∂r` | `0.0` | `1e-8` |
| 3-level residual forward | `0.0` | `1e-9` |
| KMeans initialisation via Eq. 9 | `0.0` | `1e-6` |
| Real 1-epoch entry | PASS | — |
| Checkpoint re-export reload | `0` differing items | `0` |

Tests: `10 passed` (`test_hypervq_reference.py` 7, `test_chunk_weighting.py` 3).
The chunk tests compare the sample-share rule against a full-batch mean for
2+1 and 1+2 splits and show the old equal-chunk rule deviates.

## Real-entry smoke

- `check_entry` status: **PASS**; real `train_rqvae.py`, `EPOCHS=1`, 9,922 items.
- Epoch 1 loss `2.429e-4`, reconstruction `1.698e-4`; `(a_k, r_k)` finite for all
  three levels.
- Occupancy `20 / 143 / 135`; three-code collision `0.7315`.
- Checkpoint SHA-256 `1995778079e8…`; rewritten SID SHA-256 `a460d3c6522d…`.
- Official `export_check --rewrite`: `differing_items=0`, `original_differing_items=31`,
  `same_l1=1.0`, `same_l3=1.0`; fresh reload `differing_items=0`.
- The 1-epoch SID is above the Stage3 collision gate (`0.7315 > 0.4`), so it is
  explicitly **not** a Stage3 admission; the issue forbids Stage3/Stage2 anyway.
  The high collision/low occupancy is a first-epoch observation, not a mechanism
  alignment failure.

## Audit

`python3.9 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py`:
`HyperVQ [ALIGNED]`, overall **16/16 ALIGNED**.

Evidence:
`results/research/issue354/mechanism_evidence/TIGER_2018_hypervq_rq/alignment/e4ca3ed8707f__49ada7707108__arXiv_2403_13015.json`.
Smoke: `results/research/issue782/SMOKE.json`.
Code commit: `e4ca3ed8707fc7d204c5a621d8c1470e40b7cfd4`.
