# Issue #1164 report - v61 single-card Stage2/Stage3 run

## Identity

- Locked source at start: `a41d93291b` (run snapshot records the actual source).
- Stage2 run: `stage2_3a6b5a07bf5543f583b08d8ab3032dce`.
- SID SHA-256: `664a31f9cb0a68f46e6e3ac4bc060ed32a8c1875ecd07c05bdeb442d25ab503c`.
- Stage2 checkpoint SHA-256: `8ee3e058f0d647f46653e3a10c0bf97476f358369ec19258748c694842e8f6af`.
- Stage3 run: `results/stage3_T5Train/TIGER_2018_graphrecip_v61_l3diff_rq/logs/Amazon_2018_Instruments/Dec-14-2026_02-10-21`.
- Stage3 checkpoint SHA-256: `465ff20e534e59b95511297491ded82750af85c6119129a0d473f5f9bea63e01`.

## Stage2 result

- 1000 epochs, single card, global batch 4096, seed 42, no early stop.
- G1: `col1=0/9,922`, `col2=0/9,922`, `pass=true`.
- G2: L1 Jaccard `1.0`, L2 `1.0`; L3 triple Jaccard `0.0061887571`;
  L3 token-distribution Jaccard `0.9453125`.
- Export: L1 unique 248, L2 prefix unique 6,171, L3 triple unique 8,082,
  L3 collision `0.1854464826`; L4 unique 9,922, collision 0.
- Stage2 raw 3-code collision `0.4474904253` (5482 raw unique); the exported
  four-field extension is collision-free.

## Stage3 result

- 150 epochs, single card, seed 42, beam 20, `COUNT_ONLY=True`.
- `n_eval=24,772`; `R@10=0.0660423058`, `R@5=0.0554254804`.
- Layer hits: L1 `9,411`, L2 `2,645`, L3 `2,478`, full `1,636`.
- `L2|L1=0.2810541`, `L3|L2=0.9368620`.
- L1 first-loss `15,361`, L2 first-loss `22,127`, L3 first-loss `22,294`.

## Decision

- `L1 hits 9,411 < 11,604` -> design falsifier `V61_PREFIX_LEAK`.
- `full 1,636 <= 2,136` -> also below the Phase-1 single-card baseline.
- Classification: **NEGATIVE_VALID**; do not advance to m3/m4/wedge/ffl.
- No Stage4/R2, rerank, replay, multi-seed run, or tuning.
