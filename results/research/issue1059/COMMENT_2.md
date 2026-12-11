## 2x10 determinism probe: PASS

- command: `mcp__stage2_determinism_phase_a TIGER_2018_graphrecip_v24_edgeweight_active_rq 42 10`
- result: `status=passed`, `deterministic_env=true`, `mode=STRICT`
- compare: first_batch/init/epoch_loss/SID all `true`
- epoch_loss_sha: `c4646ff611333efc99007ce4cb670ae6f2c4e1a2b8169a6b79cda89aa6e94c2b`
- sid_sha: `393e4edd5f6a7350ccf7a5f44b6966ef1a63a7387600a79d0cbb84d6825a131d`
- evidence: `results/research/issue1059/determinism/phase10_pass/result.json`
- note: the first attempt failed on a real candidate `NameError: GK`; fixed only the missing import (`geokernel_v36_recip as GK`) and added `test_identity_loader_is_wired_for_formal_main`; failed evidence retained under `determinism/failed_phase10/`.

Next: 2x520 graph-regime probe, then formal Stage2.
