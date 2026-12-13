# Issue #1172 check

| check | result | evidence |
|---|---|---|
| Stage3 trainer SHA recorded | `80bf54f1e165b6dc872dc62388e656240448ca282ae599ce6971c12042104f24` | `results/research/issue1171/TOOL_CHAINS.json` |
| Stage3 trainer matches `test_final` | yes | `test_final.stage3_trainer_sha256` equals the recorded trainer SHA; final-test file SHA `0c03e3ab...` |
| tool-chain SHA recheck | all true | `tool_chain_check.txt` (exit 0) |
| Beam-search SHA recorded | `e4a788da135f0836de2297642b4e8e6c9aa733f4802140449514255f10e38449` | `TOOL_CHAINS.json` |
| v63 written hypothesis | submitted | `V63_HYPOTHESIS.md`, `CONTRACT.md` |
| causal evidence | `155` target rows -> `5,586` L3 SID changes -> `17.51%` of Stage3 target events | `DIAGNOSIS.md`, `LEAK_EVIDENCE.json` |
| zero-flow target/SID | bitwise `array_equal` in prototype test | `tests/test_v63_operator.py` |
| prototype test command | passed | `pytest_v63.txt`: `10 passed`, exit 0 |
| Stage2/Stage3/Stage4/R2 training | none | scope boundary |
| v62 frozen | yes | no rerun, tuning or rerank |

## Test command

```
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
  -m pytest results/research/issue1172/tests/test_v63_operator.py -q
```

Result: `10 passed in 2.88s`, exit code `0` (log saved before/after command).
