# Issue #1168 check

| item | result |
|---|---|
| v62 adapter discovery | `v62_export.py` found; missing adapter raises |
| `ExportRQVAE` / `validate_manifest` | present |
| `write_manifest` compatibility | `anchor_mask` optional, target default |
| export adapter tests | `18 passed` |
| phantom SHA | `0` (38/38 `sha256sum -c` OK) |
| full-table moved fraction | `155/9922 = 0.0156218504` |
| tail moved fraction | `155/5641 = 0.0274773976` |
| target SHA | `a8055ec6...` |
| target content digest | `28b42e50...` |
| full four-code uniqueness | `9922/9922` |
| zero-flow 4-column test | `eta=0`, all `kappa=0`, all `kappa=c` pass |
| host-asset skip guard | present in `test_graphrecip.py` |
| candidate tests | `97 passed` |
| training / Stage3 / rerank | none |
