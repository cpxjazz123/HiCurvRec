# Issue #767 report — graphrecip v8 signed-curvature kernel (implementation only)

## Diagnosis
On 7,156 reciprocal motif edges, v7's absolute-curvature weights were **anti-correlated** with #729:
| metric | v7 vs #729 | v8 vs #729 |
|---|---:|---:|
| Pearson | **−0.6029** | **0.9489** |
| Spearman | −0.5624 | 0.9531 |
| sign agreement | **29.57%** | **89.35%** |

The negative-curvature blocks have median scales 3.177 and 1.736, versus positive blocks 0.429 and 0.494. v7's `|c_k|` weights therefore reversed which edges should be enhanced on this mixed-sign graph.

## v8 mechanism
- Candidate `TIGER_2018_graphrecip_geokernel_v8_rq`, from the frozen baseline; `model/*.py` byte-identical.
- `z = Σ_k (c_k/Σ|c|)(1−r_k²) + 0.5(1−mean r_k²)`, `f=z/(1+|z|)`, `K=exp(g f)`.
- Signed curvature weights; continuous, no binary gate, no motif branch. For all-positive motifs the same map reduces to near enhancement/far decay.

## Target
- `results/research/issue767/graphrecip_geokernel_v8_coords.npz`
- SHA-256 `6ab2305a0ecb595d7f0764a94df09b4c96a38a7b711b4fce982fef815d4cccc1`
- valid 2,052; kernel `0.658724–1.453885`, mean `1.040317`, enhanced `47.7921%`, damped `52.2079%`.

## Verification
- 43 tests passed; zero curvature bit-identical to `graphrecip.build_arrays`.
- Crossing-zero continuity `<1e-5`; mixed-sign both branches; target hash; stable-SVD perturbation; model byte identity.
- Four-rank DDP kernel-target smoke: `DDP_OK world=4 loss=1.63234293 coord=0.00986497`.

No Stage2, SID export/admission, Stage3, or Stage4 was run.
