# Issue #1153 check 2 - Stage3 completion

- Stage3 status: `finished`
- protocol: 150/150 epochs, `stage3_world_size=1`, `stage3_count_only=true`
- test_final: `results/stage3_T5Train/TIGER_2018_graphrecip_v60_shape_rq/logs/Amazon_2018_Instruments/Dec-13-2026_22-22-27/test_final.json`
- test_final SHA: `24c815217b8421a811730e5b0ababed8205cb241095f31c50a60b4d8d46d7253`
- R@5 / R@10: 0.06693040529630227 / 0.08000968835782335
- n_eval 24,772; hits@10 1,982
- layer_hits: L1 10,791, L2 3,143, L3 2,490, full 1,982;
  L2|L1 0.29126123621536465; L3|L2 0.7922367165128857
- checkpoint 8a9b9880c28c6b18c560eee10d9e33407677f768f3d919c5ff9eeada363a6a0c
- no `decode_trace*` / predictions / replay artifacts
- no Stage4/R2/rerank/tuning
