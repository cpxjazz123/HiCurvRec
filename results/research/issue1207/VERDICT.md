# Issue #1207 VERDICT

## Result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits | vocab/EOS |
|---|---:|---:|---:|---:|---:|---:|
| G_direct_uniform (new) | 0.080131 | 0.100234 | 0.068012 | 0.074452 | 2483 | 793/792 |
| G_uniform (learned projections, equal attention) | 0.081463 | 0.101122 | 0.068170 | 0.074553 | 2505 | 791/790 |
| G_full | 0.077063 | 0.096641 | 0.064235 | 0.070492 | 2394 | 790/789 |
| G (original adaptive) | 0.077426 | 0.096359 | 0.065985 | 0.072072 | 2387 | 784/783 |
| G9 (exploratory adaptive) | 0.081180 | 0.100315 | 0.067826 | 0.073987 | 2485 | 789/788 |

- G_direct_uniform − G_uniform: R@10 `-0.0888 pp`, R@5 `-0.1332 pp`, NDCG@5 `-0.0158 pp`, NDCG@10 `-0.0101 pp`.
- G_direct_uniform − G_full: R@10 `+0.3593 pp`; − G (adaptive): R@10 `+0.3875 pp`; − G9: R@10 `-0.0081 pp`.
- H1207-1 SUPPORTED (direct average underperforms learned-projection G_uniform); H1207-2 REFUTED; H1207-0 SUPPORTED as basis-alignment caveat.
- Structure: direct target effective rank `16.481` vs G_uniform `27.315`, G_full `19.739`; valid Pearson/Spearman/top10 `0.285/0.309/0.043` vs G_uniform `0.413/0.387/0.057`, G_full `0.324/0.306/0.047`.
- SID: direct L1/L2/L3 distinct `3/314/8001`, L3 collision `0.193610` (<0.40 gate), L1 hard ER `0.017318`, conditional G3 `5.2013`; uniform-like SID geometry was NOT recovered (direct L1 collapses to 3 codes).
- Stage5 validation vs G_uniform: top1 `-0.0323pp` p=0.519, top5 `-0.1455pp` p=0.0481, top10 `-0.5822pp` p=2.18e-10; target overlap@10 `0.3239`, valid-mask agreement `1.0`. vs G_full: top1/top5/top10 `-1.4757/-3.3395/-4.3907pp` (all p<1e-66), overlap@10 `0.0277`.
- Root cause/knowledge increment: untrained direct equal averaging is not equivalent to learned-projection G_uniform; it is still better than G_full and original adaptive G, but loses to G_uniform/G9. Independent SVD basis ambiguity remains a confound, so the comparison does not isolate projection supervision from trivial projection-scale effects. No further upstream tuning authorized by this issue.

## Acceptance checklist

| Item | Requirement | Actual | Evidence | Verdict |
|---|---|---|---|---|
| C1 | Add only G_direct_uniform, no retraining other groups | Spec `G_direct_uniform` registered in Stage2 MCP service/worker; only one new candidate tree | `tools/stage5_runtime/service.py`, `tools/stage5_runtime/target_worker.py`, `results/research/motifgraphsid/stage5_targets/rq2_G_direct_uniform/manifest.json` | PASS |
| C2 | No learnable parameters/training; reference formula/mask/zero/cancel/boundary tests | Implemented functional normalized masked average; tests 3 passed; full Stage5 suite 48 passed; monkeypatch proves no relation/train-label loaders | `tools/stage5_runtime/tests/test_stage5_direct_uniform.py` | PASS |
| C3 | Two independent target builds bitwise identical; canonical hashes | `--verify-repeat`: `arrays_equal=true`, `target_sha256_equal=true`, `content_digest_equal=true`; sha `927c1528...`, digest `44f4cd8e...` | `results/research/issue1207/target_generate.txt`, `.../manifest.json:0eca6171...` | PASS |
| C4 | Stage3 locked tree unchanged except ARM_NAME/target binding; 4-card 1000-epoch SID + metrics | Candidate tree tests 18 passed; run `stage2_acc9e32d74dd47b183b75807c2ce5a10`; SID `f197e423...`; Section-63 record `10f81282...` | `results/research/issue1207/tree_tests.txt`, `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_direct_uniform_rq/`, metrics file | PASS |
| C5 | Stage4 150-epoch deterministic dynamic-vocab test_final | Full test_final complete; vocab/EOS 793/792; R@5 0.080131, R@10 0.100234, NDCG@5 0.068012, NDCG@10 0.074452, full 2483 | `results/research/issue1207/stage4_test_final.json:4d0e9dbc...`, `stage4_results.json:e6b018ba...` | PASS |
| C6 | Stage5 collect diagnostics; paired comparisons; report negative results honestly | Collected vs G_uniform and G_full; paired validation deltas/McNemar/bootstrap and target geometry recorded; per-sample test unavailable due count-only, documented | `stage5_collect_uniform.json:18331ae6...`, `stage5_collect_full.json:30e53e97...`, `REPORT.md:1e07c734...` | PASS |
| C7 | Commit/push, report, issue closure | All source/tests/evidence committed; issue commented and closed | commit history + `results/research/issue1207/COMMENT_01.md` + close comment | PASS |

## Verification and closure

- Production implementation: YES (`G_direct_uniform` in Stage2 MCP service/worker; no training path executed in target builder).
- Required tests executed: YES (`tdd_red.txt`, `tdd_green.txt`, `stage5_suite.txt`, `tree_tests.txt`; all exit code 0 after implementation).
- Required training completed: YES (Stage3 run `stage2_acc9e32d74dd47b183b75807c2ce5a10`; Stage4 test_final copied above; Stage5 collect bundles above).
- Infra boundary respected: YES — `INFRA_BEFORE.sha256` 97 public-infra files checked OK at close (`INFRA_CHECK.log`); only `tools/stage5_runtime` mechanism spec/worker/tests + candidate tree/target/evidence changed. No public Stage2/Stage3/Stage4 runtime, assets, Stage3 trainer, or CLAUDE rules modified.
- Remaining actionable item: NO (only issue closure/commit under issue scope).
- Per-sample test Top-10: NOT_AVAILABLE for candidate because Stage4 MCP enforces `GENREC_COUNT_ONLY=1`; control per-sample NPZ paths are recorded in `stage4_results.json`; no retraining/tuning performed.
