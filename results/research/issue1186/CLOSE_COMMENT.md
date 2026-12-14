## #1186 result: NEGATIVE_VALID

Stage2 completed 1,000 epochs on the locked v63 tree:
- 4-code unique `9,922 / 9,922`, G1 `0 / 9,922`
- SID SHA-256 `88040b2e9e31ff5e38a581778083b85c826acaeec375b9f056c2d32285d1114e`

Stage3 completed 150 count-only epochs (`n_eval=24,772`):
- L1 `9,420`, L2 `2,716`, L3 `2,572`, full `1,621`
- Recall@10 `0.0654368`, NDCG@10 `0.0511245`
- L1 first-loss `15,352`; L2|L1 `0.288323`; L3|L2 `0.946981`

This is `NEGATIVE_VALID`: the stage-A gate requires `L1 >= 11,604` and
`full > 2,136`; both fail (full delta `-515`). v63 stops. No Stage4/R2/replay/
rerank/postprocess. Next non-tuning hypothesis: restore L1 capacity/assignment
before suffix permutation.

Evidence: `results/research/issue1186/` and the immutable Stage2/Stage3 run
directories.
