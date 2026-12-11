## 2x520 graph-regime probe: PASS

- command: `mcp__stage2_determinism_phase_a TIGER_2018_graphrecip_v24_edgeweight_active_rq 42 520`
- result: `status=passed`, `deterministic_env=true`, `mode=STRICT`
- compare: first_batch/init/epoch_loss/SID all `true`
- epoch_loss_sha: `4f99733d44a62677b304f916bbd08ccf4d61c47016dd06c605881e38d3b69953`
- sid_sha: `69472c709363ea45d4fc798a953305e16df9a0904b994672ea978f448d8fc50a`
- checkpoint sha (run1/run2 identical): `f9a7b4b6889100678f17c4f1de8c6e871dd437b8b18f85a578081a269ee375cb`
- evidence: `results/research/issue1059/determinism/phase520_pass/result.json`

The run crosses RAMP_START_EPOCH=500; the graph term is active at the compared endpoint. Next: formal single-card Stage2.
