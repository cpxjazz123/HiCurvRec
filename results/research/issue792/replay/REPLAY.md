# Replay of TIGER_2018_graphm3_geokernel_v11_rq (stage2_52625d218fc2484693c497faff5e1598)

Status: **FAIL**

| check | expected | actual | tolerance | status |
|---|---|---|---|---|
| sid_chain:distinct_l3_triples | None | 9201 | 0 | FAIL |
| sid_chain:distinct_l2_prefixes | None | 5615 | 0 | FAIL |
| sid_chain:l3_collision | None | 0.0726668010481758 | 1e-10 | FAIL |
| sid_chain:l3_refinement_gain_bits | None | 1.0735522192511109 | 1e-10 | FAIL |
| independent_reduction:test_recall@5 | 0.07407556919102212 | 0.07407556919102212 | 1e-10 | PASS |
| independent_reduction:test_recall@10 | 0.09272565800096884 | 0.09272565800096884 | 1e-10 | PASS |
| independent_reduction:test_ndcg@5 | 0.06263531277880274 | 0.06263531277880294 | 1e-10 | PASS |
| independent_reduction:test_ndcg@10 | 0.0686129664138275 | 0.06861296641382772 | 1e-10 | PASS |
| artefact:test_final | a99d3452a33f2bcaebc9807e5cd7001d4555f1ff63b735254c6ff05478522d66 | a99d3452a33f2bcaebc9807e5cd7001d4555f1ff63b735254c6ff05478522d66 |  | PASS |
| artefact:sid | 81ae1435bab32b69a165be1750a4800b5326886413e690c74f288aabfb7f4225 | 81ae1435bab32b69a165be1750a4800b5326886413e690c74f288aabfb7f4225 |  | PASS |
| artefact:stage2_checkpoint | 535b5faa7fb85b39c7239029c76485130a4eaa557e52db3afb81705c2c89888c | 535b5faa7fb85b39c7239029c76485130a4eaa557e52db3afb81705c2c89888c |  | PASS |
| artefact:stage2_export_manifest | 25a5ee682972d11f7b110edf16547cdd137fda9abf3abb82bf34bf04352f22f4 | 25a5ee682972d11f7b110edf16547cdd137fda9abf3abb82bf34bf04352f22f4 |  | PASS |
| artefact:archive_binding | 5f13f34b28b5e4502fc8178f712c3c4e52e63cbfb5272616774734e7603070e6 | 5f13f34b28b5e4502fc8178f712c3c4e52e63cbfb5272616774734e7603070e6 |  | PASS |
