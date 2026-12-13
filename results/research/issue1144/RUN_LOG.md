# Issue #1144 run log

- `INFRA_MODE=FROZEN`; implementation + one offline pre-check.
- Pre-registration SHA `0a482301...`.
- Tree `TIGER_2018_graphrecip_v59c_alignswap_rq`; `pairswap.py` updated;
  trainer wiring updated; only L1 column.
- `pytest .../tests/test_pairswap.py -q`: 11 passed (4.71 s).
- `pytest .../tests -q`: 75 passed (31.47 s).
- Diagnostic: shell wall 132.64 s (internal 28.69 s), exit 0.
- D1: Hungarian alignment; fit NN agreement 0.129630 vs 0.003906 random.
- D2: eta 0.0676875; reassigned 0.037037.
- D3: signed cost; rho 0.051238; degree controls 28 distinct sets.
- Observed cut reduction 0.002192; advantage -0.015840; pooled p 0.784346;
  Jaccard 1.0 → PREFIX_CHANNEL_CLOSED.
- Implementation commit `8d2743242b`; no Stage2/SID/Stage3/Stage4/R2/replay/training/tuning.
