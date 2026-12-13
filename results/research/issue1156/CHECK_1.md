# Issue #1156 check 1 - host and artifact checks

| check | result |
|---|---|
| `check_hashes.py` (issue #1154) | 18 files, `bad=[]` |
| frozen Delta | `f1ea4cc23722bf84527018d2bca8c541b02baa979e03d41b1ccead86f3bcb57d` |
| authoritative Phase-1 SID | `221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0` |
| frozen graph (`forward.npz`) | `775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc` |
| model files | 4/4 match `a6360fa8/54b474ee/34a61543/a471b26d` |
| Stage2 source digest | `d405849601a348be61e81a4615dedc30b6cc156dd0521b607460678e33c96481` |
| Stage2 SID | `4df7bdb10c85d29b229a7c7bb9234740ae5c51d2b7d92e2b41d160d9fd48cd53` |
| Stage2 L1 audit | 9,922 items, 0 mismatches, `stage2_changed=0` |
| Stage2 collapse | last `0.962086 >= 0.7`; no trigger |
| Stage3 | 150/150 epochs, `COUNT_ONLY=true`, `compile=false`, run `Dec-13-2026_23-50-48` |
| Stage3 test | `L1=10410`, `L2=2982`, `L3=2375`, `full=1857`, `R@10=0.074964` |

The Stage2 run is `stage2_82847f81a9c145faa3cc8d207694c74d`; Stage3 output is
`results/stage3_T5Train/TIGER_2018_graphrecip_v60_shape_rq/logs/Amazon_2018_Instruments/Dec-13-2026_23-50-48/`.
`COUNT_ONLY` intentionally writes no predictions and no decode trace.
