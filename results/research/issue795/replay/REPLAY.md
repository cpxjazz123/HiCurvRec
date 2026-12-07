# Replay of TIGER_2018_graphm3_geokernel_v12_rq (stage2_9a3b869693574d2e9e118c1f031b1439)

Status: **FAIL**

| check | expected | actual | tolerance | status |
|---|---|---|---|---|
| sid_chain:distinct_l3_triples | None | 9200 | 0 | FAIL |
| sid_chain:distinct_l2_prefixes | None | 5501 | 0 | FAIL |
| sid_chain:l3_collision | None | 0.07276758718000398 | 1e-10 | FAIL |
| sid_chain:l3_refinement_gain_bits | None | 1.0904923118175187 | 1e-10 | FAIL |
| independent_reduction:test_recall@5 | 0.07137090263200388 | 0.07137090263200388 | 1e-10 | PASS |
| independent_reduction:test_recall@10 | 0.08828516066526723 | 0.08828516066526723 | 1e-10 | PASS |
| independent_reduction:test_ndcg@5 | 0.06130123834226944 | 0.061301238342269616 | 1e-10 | PASS |
| independent_reduction:test_ndcg@10 | 0.06671328460958371 | 0.06671328460958403 | 1e-10 | PASS |
| artefact:test_final | 347f2786e635397466c41c906dd52e349bb184796825cdbeca5af8d8a54d8dc6 | 347f2786e635397466c41c906dd52e349bb184796825cdbeca5af8d8a54d8dc6 |  | PASS |
| artefact:sid | 112c2a09a9ffd4186968b41f17716a3d880d3a430ed23df3915b7160fbe90c43 | 112c2a09a9ffd4186968b41f17716a3d880d3a430ed23df3915b7160fbe90c43 |  | PASS |
| artefact:stage2_checkpoint | 311c98983a300d0f568abcd2add0f0dd05bed6947da8926f91df6c3da5b05def | 311c98983a300d0f568abcd2add0f0dd05bed6947da8926f91df6c3da5b05def |  | PASS |
| artefact:stage2_export_manifest | 740e8b0ef5897f9c8b4222df006986732a69bc2cca004938b29ab1a17c1cb3b4 | 740e8b0ef5897f9c8b4222df006986732a69bc2cca004938b29ab1a17c1cb3b4 |  | PASS |
| artefact:archive_binding | c8a57b846c7c510123c3fc05d78c5227ed818ce43d359b8b0a2eb20c57f8a0f2 | c8a57b846c7c510123c3fc05d78c5227ed818ce43d359b8b0a2eb20c57f8a0f2 |  | PASS |
