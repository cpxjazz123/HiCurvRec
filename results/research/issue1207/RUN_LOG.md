# Issue 1207 RUN_LOG

- Head at start: `0d581dcce` (loop hook regression test on main).
- INFRA_MODE: `FROZEN` (issue authorizes one research group and requires existing Stage2/3/4/5 MCP infrastructure; no public infra changes beyond the existing Stage5 mechanism spec table/target worker for the new `G_direct_uniform` mechanism and its dedicated tests).
- Acceptance checklist frozen: C1 spec/target MCP; C2 direct fusion tests (no params/training/relation reads, mask/zero/cancel boundaries); C3 repeat-verified target; C4 locked candidate tree tests + 4-card 1000-epoch Stage3 + Section-63 metrics; C5 150-epoch Stage4 T5 full test_final dynamic vocab; C6 Stage5 collect/paired stats/report; C7 evidence/commit/push/comment/close.
- Reused: canonical view cache and G_uniform/G_full frozen results; no retraining of historical groups.
- Infra before fingerprint: `results/research/issue1207/INFRA_BEFORE.sha256` (97 files).
- G_direct_uniform target generated with Stage2 MCP `--verify-repeat`: sha256 `927c1528...`, digest `44f4cd8e...`; tests 3 passed + full Stage5 suite 48 passed; candidate tree tests 18 passed.
- Stage3 RQ-VAE run `stage2_acc9e32d74dd47b183b75807c2ce5a10` completed; SID `f197e423...`; metrics `.../f197e423...json`.
- Stage4 T5 150 epochs completed; test_final copied to `stage4_test_final.json`; R@10 `0.100234`, R@5 `0.080131`, NDCG@5 `0.068012`, NDCG@10 `0.074452`, full hits `2483`, dynamic vocab/EOS `793/792`.
- Stage5 collect vs G_uniform and G_full completed and saved; report and verdict generated; public infra 97/97 hashes OK.
- Note: Stage4 MCP count-only means candidate test per-sample predictions are NOT_AVAILABLE; documented in REPORT/VERDICT; no config tuning or retraining.
