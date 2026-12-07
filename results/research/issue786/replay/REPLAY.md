# Replay of TIGER_2018_graphwedge_geokernel_v11_rq (stage2_95c70f95854047d499edf251395c0ad7)

Status: **FAIL**

| check | expected | actual | tolerance | status |
|---|---|---|---|---|
| sid_chain:distinct_l3_triples | None | 9543 | 0 | FAIL |
| sid_chain:distinct_l2_prefixes | None | 6357 | 0 | FAIL |
| sid_chain:l3_collision | None | 0.03819794396291065 | 1e-10 | FAIL |
| sid_chain:l3_refinement_gain_bits | None | 0.8910763325591944 | 1e-10 | FAIL |
| independent_reduction:test_recall@5 | 0.08267398675924431 | 0.08267398675924431 | 1e-10 | PASS |
| independent_reduction:test_recall@10 | 0.10370579686743098 | 0.10370579686743098 | 1e-10 | PASS |
| independent_reduction:test_ndcg@5 | 0.06955392998183699 | 0.06955392998183726 | 1e-10 | PASS |
| independent_reduction:test_ndcg@10 | 0.07628166616860532 | 0.07628166616860578 | 1e-10 | PASS |
| artefact:test_final | c6e897637db1959498a86e3fda8871881ed62bfc56253e0080705681711d7028 | c6e897637db1959498a86e3fda8871881ed62bfc56253e0080705681711d7028 |  | PASS |
| artefact:sid | 09e79a2d85f907969798191d4ac116a7620b5e8111c81a66692cbfa750dff6cd | 09e79a2d85f907969798191d4ac116a7620b5e8111c81a66692cbfa750dff6cd |  | PASS |
| artefact:stage2_checkpoint | fb3b7adc07ef880c399c2bbd76893c63f272d0c137dd2665df6baece83dd45c3 | fb3b7adc07ef880c399c2bbd76893c63f272d0c137dd2665df6baece83dd45c3 |  | PASS |
| artefact:stage2_export_manifest | 665461af54516a90f0e336e345ab28c37ace4eab6be0ec4d6a53816fac47fc95 | 665461af54516a90f0e336e345ab28c37ace4eab6be0ec4d6a53816fac47fc95 |  | PASS |
| artefact:archive_binding | 346b53d0a45851c74b427d0cf56a7621437d2e71ccb7fff9af8d83b5f7657ebd | 346b53d0a45851c74b427d0cf56a7621437d2e71ccb7fff9af8d83b5f7657ebd |  | PASS |
