# Issue #1108 run log

Documentation/implementation only; no training.

| step | action | result |
|---|---|---|
| copy | recip k64 baseline -> `TIGER_2018_graphrecip_v43_mixedselect_rq` | done |
| arm identity | `ARM_NAME` and guard updated | done |
| mechanism | frozen c/scales + four-block issue729 geodesic | done |
| selection | `VQLayer._distances` mixed; `init_codebook` Euclidean | done |
| tests | `pytest .../tests -q` | 73 passed |
| DDP | 4-rank gloo `scripts/ddp_smoke.py` | exit 0, `DDP_OK world=4` |
| target | issue956 target SHA/digest unchanged | verified |
| boundary | no Stage2/SID/Stage3/Stage4/R2 | respected |
