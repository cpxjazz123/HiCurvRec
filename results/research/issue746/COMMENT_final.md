## #746 — target not met

Stage3 **2,332 / 24,772**, R@10 **0.09413854** — below v1 2,478, v2 2,479, and the frozen baseline 2,451.

Edge attribution confirms v2's blind spot: #579 decays 3,402 edges that v2 enhances, and those edges have Block-0 |d| median 8.2075 vs 0.4080 elsewhere. v3 restored absolute joint distance with a rational non-saturating map; its edge ranking matches #579 at Spearman **0.99983** and range `[0.1616,1.2247]`, but the stronger decay is too aggressive for retrieval.

Stage2 SID `aff10970…`, L1 hard ER `18.7141`, L3 collision `0.040012`. Stage3 was launched through clean MCP `stage3_start` (ddp4, per-rank 4096). Stage4 is **FAIL** on audit batch (`4096 != 1024`) and missing trace; replay gave 1,044 rank mismatches, so no trace and no R2. Not archive evidence; do not migrate.
