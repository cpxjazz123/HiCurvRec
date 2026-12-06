## #744 — target not met

**2,479 / 24,772**, R@10 **0.1000726627**; **+1 vs #741 (2,478)** and **−131 vs #579 (2,610)**. The scale-normalised/asymmetric v2 kernel produced the intended range (`K 0.198281–1.392500`, mean `0.766808`, enhanced `35.97%` / damped `64.03%`) but did not materially improve retrieval.

Stage2: SID `d6953fb8…`, L1 hard ER `16.409352`, L3 collision `0.0399113`. Stage3: 4 ranks, global train batch 4,096, 150 epochs, beam 20.

**Not archived:** this run was launched outside the MCP warm path, so `test_final.json` lacks `archive_binding` fields; replaying the saved checkpoint gave 2,514 hits and 1,094 rank mismatches, so `decode_trace.npz` was correctly refused. Stage4 is **FAIL** on missing bindings, not on a verified mechanism failure. No R2 upload.

Decision: v2 is not the answer; do not migrate it. A future v3 needs a clean MCP-dispatched run.
