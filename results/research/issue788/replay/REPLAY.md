# Replay of TIGER_2018_graphm4_geokernel_v11_rq (stage2_252a87b8df114ef6b9656f274c87b49c)

Status: **FAIL**

| check | expected | actual | tolerance | status |
|---|---|---|---|---|
| sid_chain:distinct_l3_triples | None | 9571 | 0 | FAIL |
| sid_chain:distinct_l2_prefixes | None | 6488 | 0 | FAIL |
| sid_chain:l3_collision | None | 0.035375932271719424 | 1e-10 | FAIL |
| sid_chain:l3_refinement_gain_bits | None | 0.8432708942166567 | 1e-10 | FAIL |
| independent_reduction:test_recall@5 | 0.07581139996770547 | 0.07581139996770547 | 1e-10 | PASS |
| independent_reduction:test_recall@10 | 0.09446148877765219 | 0.09446148877765219 | 1e-10 | PASS |
| independent_reduction:test_ndcg@5 | 0.06456483383112122 | 0.06456483383112145 | 1e-10 | PASS |
| independent_reduction:test_ndcg@10 | 0.07056500560942103 | 0.07056500560942137 | 1e-10 | PASS |
| artefact:test_final | bf16127b2994429d29ca36ffb54060a1dea09d87b4af1d113aa3f23b1a25dffc | bf16127b2994429d29ca36ffb54060a1dea09d87b4af1d113aa3f23b1a25dffc |  | PASS |
| artefact:sid | eb334168e66b37e858757751627a230624e1260222591d28959a88f8b8002e9d | eb334168e66b37e858757751627a230624e1260222591d28959a88f8b8002e9d |  | PASS |
| artefact:stage2_checkpoint | bc0eb20fbe6fa48b05d325b32421115a3c0e66e769ff0fe44eb8fbc93d8675cd | bc0eb20fbe6fa48b05d325b32421115a3c0e66e769ff0fe44eb8fbc93d8675cd |  | PASS |
| artefact:stage2_export_manifest | 546515a54ef7ac54c0764c6a32d5bd7ea360c7fbb8bcafae43952266324978d2 | 546515a54ef7ac54c0764c6a32d5bd7ea360c7fbb8bcafae43952266324978d2 |  | PASS |
| artefact:archive_binding | 89650e3906da209e10b77d19ebf3e369dc6ef76712dca23b5eb2ce66cf2d4aaa | 89650e3906da209e10b77d19ebf3e369dc6ef76712dca23b5eb2ce66cf2d4aaa |  | PASS |
