# Issue #564 verdict — GeoQuantRQ

## Outcome

**REJECTED at the mandatory SID gate.**  The implementation is fault-free, but
the exported taxonomy is too collapsed to enter Stage3.  Per Issue #564 Section
3, Stage3, Stage4 and R2 were not run.

| quantity | value |
|---|---:|
| Stage2 run | `stage2_d6893ec0c8484f7a8a37af00155a640d` |
| exit / epochs / wall | `0` / `1000` / `307.3 s` |
| SID SHA256 | `0c71f819303cc145169101e4a936082d588d29e6720a6b64a70ce6f7723353ba` |
| three-level collision | **`0.8538601088490224`** (limit `0.40`) |
| L1 / L2 / L3 unique codes | `2 / 100 / 211` |
| raw unique SIDs | `1450 / 9,922` |
| L1 max bucket | `5927` |
| final `c_eff` | `[-0.31871453, 0.62221783, 0.66094804, 0.64508620]` |
| calibration log distortion / Spearman | `0.00483512` / `0.95586866` |
| audit loss / swap delta | `0.262531996` / `4.59254e-05` |
| final train loss / recon / graph | `151513.8342` / `0.00014127` / `0.00527` |
| L1 hard ER | `1.0415203655710001` |
| L1 positive / negative hit rate | `0.5360487647` / `0.5146791003` |
| conditional log enrichment | `0.5942834130` |
| gate `allow` | **`false`** |
| diagnostic `quant_error` | `458.5502014` |
| diagnostic `effective_rank` | `1.0000000007` |

The diagnostic vector numbers were measured with the explicit collision waiver
**only as a diagnostic** and were never used to enter Stage3.  The hard gate
result is the `allow=false` record.

## Root cause and hypotheses

The frozen calibrated curvature removed the learnable metric-shrinkage path:
`c_eff` was exactly zero for the KMeans initialization, `0.5 c*` at epoch 50,
and `c*` after epoch 100; no parameter received a curvature gradient.

- **H28 REFUTED:** freezing curvature did not preserve L1 occupancy; L1
  collapsed to two codes and collision remained `0.8539`.
- **H27 / H29 SUPPORTED:** collapse persists after the metric-shrinkage shortcut
  is removed, so assignment/codebook capacity is now the leading explanation.
- **H30 INCONCLUSIVE:** no Stage3 score exists because the gate stopped the
  chain.
- **H26** from #562 remains supported: the original learned curvature path was
  a real shortcut; removing it alone is insufficient.

## What changed

The candidate copies the #501 `graphwedge` coordinate/wedge primitives, uses
the #562 `curvquant.py`/`curvdiff.py` operators, freezes `c*` at the deterministic
#550 calibration, and anneals from exact zero over 100 epochs.  The KMeans
initialization is at `c_eff=0`; training and export use the declared schedule.
No positive/negative behaviour pairs, full-graph co-occurrence, reruns, seeds,
ablations, or reference retraining were used.

## Verification

- `python3.9 -m pytest TIGER_2018_graphwedge_geoquant_rq/tests -q` -> `44 passed`.
- Four-rank gloo smoke -> `DDP_OK world=4 loss=0.23901902 coord=0.01744233
  curvature_scale=1.0 token_consistent=True`.
- `torch.autograd.gradcheck` on `curvdiff` geometry passes; same-degree topology
  test changes `c*`.
- Correct provenance and per-file hashes in `PROVENANCE.json`; target calibration
  hash `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`.

## Knowledge increment

The negative result narrows the next mechanism: do not spend another run on
curvature ownership alone.  The unresolved object is the hard assignment /
codebook capacity under a frozen geometry; any next issue must test that object
directly and still pass the unchanged SID gate before Stage3.
