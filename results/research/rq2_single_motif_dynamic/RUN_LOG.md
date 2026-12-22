# Issue 1208 RUN_LOG

- Starting HEAD: `cc6ea3bc8d874c0c1efd5e2f4042a8ca6b7465c9`.
- INFRA_MODE: `FROZEN`; issue explicitly limits work to Stage4 T5 reruns for three existing single-motif arms; no public infra changes.
- Acceptance checklist: C1 artifact/hash verification; C2 layout test + legality; C3 three Stage4 MCP runs only; C4 metrics/layer hits/per-sample arrays + deltas; C5 report/JSON/commit/closure.
- Reused: existing Stage2 targets, Stage3 RQ-VAE checkpoints and SID exports (P4 run `stage2_1131f438...`, K13 `stage2_df8bc584...`, C4 `stage2_4aee9698...`); no Stage2/Stage3 retraining.
- Infra before fingerprint: `results/research/rq2_single_motif_dynamic/INFRA_BEFORE.sha256`.
- Stage4 MCP run logs/status kept in this directory; per-sample arrays produced via existing diagnostic test-only tool only after each formal run.
