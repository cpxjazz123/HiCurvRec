# #909 post-Stage3 checklist (single-GPU run)

Generation: `results/stage3_T5Train/TIGER_2018_graphm4_geokernel_v28_rq/logs/Amazon_2018_Instruments/Dec-08-2026_13-34-07`

1. Analysis: `genrec_env_v2/python3.9 results/research/issue909/analyze_stage3.py` → `STAGE3_ANALYSIS.json`
2. Stage4 audit (MCP):
   `arm=TIGER_2018_graphm4_geokernel_v28_rq`
   `generation=results/stage3_T5Train/TIGER_2018_graphm4_geokernel_v28_rq/logs/Amazon_2018_Instruments/Dec-08-2026_13-34-07`
   `include_passing=true`
3. R2: `genrec_env/python3.10 results/research/issue139/upload_stage3.py TIGER_2018_graphm4_geokernel_v28_rq --generation logs/Amazon_2018_Instruments/Dec-08-2026_13-34-07`
4. Compare: `genrec_env_v2/python3.9 results/research/issue909/stage4_compare.py`
5. Docs: VERDICT/REPORT/PROGRESS/COMMENT_final with single-GPU caveat (world_size=1, global batch 1024).
