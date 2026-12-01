# Issue #369 INFRA.md

Mode: `FROZEN`.

## Assets and frozen inputs

| Need | Path | sha256 | Verdict |
|---|---|---|---|
| Item universe / index | `results/stage0_build_parquet_2018/items.parquet` | `bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5` | PASS; `item_id` is contiguous 0..9921, matching the 9,922 embedding rows |
| Training transitions | `results/stage0_build_parquet_2018/train.parquet` | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` | PASS; matches the issue's frozen train SHA |
| Content embeddings | `stage1_GeneEmbedding/output_2018/sentence_t5.npy` | `9203455102bb827891dd201add6c4fc6e479beadae4e9e055e6060befbf90a4b` | PASS |
| Evaluation split | `results/stage0_build_parquet_2018/valid.parquet` | `c6d90d58435f0eac148ce88588de80557becaa8c6413859a67eed0a7c7d7180d` | PASS |
| Evaluation split | `results/stage0_build_parquet_2018/test.parquet` | `d878decb22c1d289a197575f0c87c0ace11ba4dbcd90a5128a4c177e32c3d557` | PASS |
| Behaviour graph asset | `assets/manifest.json` | recorded in `INFRA_BASELINE.sha256` | Not used: #369's graph is built from the frozen train parquet by the issue's own rule, and is not a public `assets/` entry |

No new or rewritten `assets/` binary. The transition graph is a mechanism input derived from the frozen train parquet
and published inside the candidate/issue evidence with its SHA, per the issue text.

## Public component baseline (`path:sha256`, captured before any change)

`INFRA_BASELINE.sha256` contains every `tools/iteration/**/*.py`, `tools/research/stage2/**/*.py`,
`tools/research/verification/**/*.py`, plus `assets/manifest.json`, `stage3_T5Train/train_HG-Rec.py`, `CLAUDE.md`,
`.agent/skills/complete-open-issue/SKILL.md` and the frozen data files. The combined digest of that listing is
`9ca841ce46a7537ef4d54d68acb6797e67ba5c32aa7f5abbf89de0b5750c5a90` (self file excluded). It is recomputed before
training dispatch and before archival/closure; this file records the result at each node.

## Hardware and interpreters

- GPUs: 4x NVIDIA L40S, 46,068 MiB each; no live trainer at start. `nvidia-smi` index 0..3.
- Stage2 interpreter: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`.
- Stage3 interpreter: `/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10`.
- MCP servers: not mounted by the harness in this session; the existing `tools/stage2/server.py` and
  `tools/stage3/server.py` implementations are driven through their own stdio JSON-RPC protocol.

## Old mechanism archive (§1.0a)

Before copying the new candidate, every old mechanism directory at `stage2_RQ-VAE/` top level was moved to
`stage2_RQ-VAE/_archive/` with `git mv`: `TIGER_2018_drqv_rq`, `TIGER_2018_grit2_rq`, `TIGER_2018_gritaux_rq`,
`TIGER_2018_letter2_rq`, `TIGER_2018_letter3_rq`, `TIGER_2018_qinco2_rq`, `TIGER_2018_qincoaux_rq`,
`TIGER_2018_r3aux_rq`, `TIGER_2018_r3sc_rq`, `TIGER_2018_rot2_rq`, `TIGER_2018_rotaux_rq`.
`baseline/` and `_archive/` stayed in place. No trainer was live at the time. Frozen evidence directories under
`results/` were not moved.

## Node checks

| Node | Recomputed digest | Verdict |
|---|---|---|
| Start | `9ca841ce46a7537ef4d54d68acb6797e67ba5c32aa7f5abbf89de0b5750c5a90` | PASS |
| Before formal Stage2 dispatch | pending | pending |
| Before archive/close | pending | pending |
