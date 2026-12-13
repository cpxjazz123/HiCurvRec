# Issue #1167 check 1

| item | result |
|---|---|
| candidate | `stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq` |
| copy source | v61 audited skeleton / `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq` |
| `model/*.py` baseline identity | 4/4 byte-identical |
| anchor rule | smallest visible-degree mass prefix >= 80%, id-desc tie-break |
| `|A|` / `|~A|` | `4281` / `5641` |
| anchor degree mass | `0.8000372733` |
| v61 moved target rows | `1580` |
| tail ∩ v61 moved | `155` |
 | tail moved / fraction | `155` / `0.0274773976` |
 | full-table moved fraction | `155/9922 = 0.0156218504` |
| tail relative target norm | `0.0556996587` |
| full four-code uniqueness | `9922 / 9922` |
| anchor full-tuple mismatches | `0` |
| tail L1/L2 mismatches | `0 / 0` |
| L4 collision range | `768..776` |
| `g1_check.py` | `pass=true`, `col1=0`, `col2=0` |
| candidate tests | `97 passed` |
| training / Stage3 / rerank | none |
