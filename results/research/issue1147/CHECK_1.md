# Issue #1147 check 1

- Command: `python3.10 results/research/issue1147/run_rerank.py`
- Log: `results/research/issue1147/rerank.log`
- Exit: `1` (expected: all three performance gates are false; no runtime error)
- Wall: 31.95 s
- Output: `RERANK.json` SHA `5ed5a930...`
- Baseline 2,136; observed 2,135; control max 2,140; p 0.08319; margin -5.

- Command: `python3.10 -m pytest results/research/issue1147/tests -q`
- Log: `results/research/issue1147/pytest.log`
- Exit: `0`; **9 passed** in 6.63 s.
