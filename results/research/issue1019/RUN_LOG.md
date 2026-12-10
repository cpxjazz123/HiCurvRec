# Issue #1019 run log

Locked SHA: 1a0142e033. Single card; COUNT_ONLY Stage3 via a dedicated MCP mount
(`GENREC_COUNT_ONLY=1`). No Stage4/R2/replay.

| motif | Stage2 dispatch | SID SHA-256 | gate | Stage3 |
|---|---|---|---|---|
| wedge | stage2_3ebc8ddbea5c41d89f7fb235f26d506d | 3376efec30c44506b4f8b430d8e6c6fc8b10cf83d0f691361d8f259227283952 | PASS | COUNT_ONLY done (Dec-10-2026_17-04-27) |
| m4 | stage2_35468bfb6e3e45cd842ff7a7202b9d36 | f81bd8f687c7cffd3826265316da3ca78107514125b3c8c6c10919cb1c0042da | PASS | COUNT_ONLY done (18-13-58), 1861 NEGATIVE |
| m3 | stage2_d027bd37e0664ba0924e68559dbdbf06 | cd6dfe800b4b42abb17f35724cb46c9b922306f3137e3b4ea2e263d14a6fad69 | PASS | COUNT_ONLY done (19-24-09), 1822 POSITIVE |
| recip | stage2_35fd35529f9e46c48217122f4b82472d | 01c8e0bfa8398603eaa12f780144559709b4ee9a750dc6d03133240d12505a38 | PASS | COUNT_ONLY done (20-10-49), 1802 NEGATIVE |
| ffl | stage2_1032bf9c5235404793e7142ea7502a63 | 0a404a599ee66c0824cf2c266720d1be3182d00ef20cf1b6919374115c361c02 | PASS | COUNT_ONLY done (20-57-54), 1796 PARTIAL |

Stage2: 1000 epochs, single card, micro-batch 1024 x accum 4 = global 4096.
SID metrics and capacity guards: `SID_METRICS.json`, `SID_GUARDS.json`.
Target lineage: `TARGET_LINEAGE.json`.

## Invalid Stage3 attempts (excluded, per §101 fail-closed)
- wedge `Dec-10-2026_15-00-03`: launched before the COUNT_ONLY mount was effective; wrote trace. Discarded.
- wedge `Dec-10-2026_15-50-09`: inherited a non-COUNT_ONLY warm daemon; aborted at epoch 1. Discarded.
- wedge `Dec-10-2026_15-52-56`: COUNT_ONLY active but the launcher forces PER_USER_DUMP=True,
  so the trainer raised `COUNT_ONLY and PER_USER_DUMP are mutually exclusive` after epoch 150.
  Fixed with `normalize_test_flags()` in the trainer; regression test added (§101 suite 38 passed).
- wedge `Dec-10-2026_17-04-27`: accepted COUNT_ONLY run (predictions=None, stage3_count_only=true).

## Count-only flag plumbing
The stage3 MCP mount must be created with `--env GENREC_COUNT_ONLY=1` before the bare `--`;
`o2ctl mcp mount ... --env K=V -- cmd` is required. Verified in `/proc/<daemon>/environ`.

## Results so far
| motif | hits@10 | Phase 1 | S_single | verdict |
|---|---:|---:|---:|---|
| wedge | 1,937 | 1,981 | 2,011 | NEGATIVE |
| m4 | 1,861 | 2,021 | 2,051 | NEGATIVE |
| m3 | 1,822 | 1,778 | 1,808 | POSITIVE |
| recip | 1,802 | 2,136 | 2,166 | NEGATIVE |
| ffl | 1,796 | 1,769 | 1,799 | PARTIAL |
