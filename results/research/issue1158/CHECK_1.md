# Issue #1158 check 1

| check | result |
|---|---|
| G1 script on v60g | `col1=0`, `col2=7127`, `pass=false` |
| Phase-1 SID | `221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0` |
| v60g SID | `4df7bdb10c85d29b229a7c7bb9234740ae5c51d2b7d92e2b41d160d9fd48cd53` |
| v60 freeze ledger | `results/research/issue1157/LEDGER.json` |
| training | none |
| Stage3 rerank | none |

G1 demonstrates why the old "keep SID strings unchanged" branch is unusable:
v60g only freezes column 1; column 2 moved on 7,127 items.
