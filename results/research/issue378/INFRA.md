# Issue #378 INFRA — FROZEN mode

## 1. Protected components at round start

`results/research/issue378/INFRA_BASELINE.json` is the `tools/iteration/integrity.py::snapshot` of:

- `tools/iteration/`
- `tools/research/stage2/`
- `tools/research/verification/`
- `tools/graph_infra/`
- `tools/issue252/`, `tools/issue253/`
- `assets/manifest.json`
- `stage3_T5Train/train_HG-Rec.py`
- `CLAUDE.md`
- `.agent/skills/complete-open-issue/SKILL.md`
- `assets/behavior_graph_2018/`

244 files, `missing = []`. The end-of-round snapshot is compared with the same tool (no new detector).

## 2. Assets reused (no rebuild)

| need | asset | identity | mode |
|---|---|---|---|
| item graph | `assets/behavior_graph_2018/undirected.npz` | sha256 `21307d05...` | read-only; verified |
| item mapping | `assets/behavior_graph_2018/item_ids.npy` | sha256 `d425d664...` | read-only; verified contiguous 0..9921 |
| graph metadata | `assets/behavior_graph_2018/metadata.json` | sha256 `7b6ccc7f...` | read-only; fingerprint source |
| training table | `results/stage0_build_parquet_2018/train.parquet` | sha256 `813b24be...` | read-only |
| content vectors | `stage1_GeneEmbedding/output_2018/sentence_t5.npy` | sha256 `92034551...` | read-only |

The derived 32-dimensional target is mechanism evidence, not a public `assets/` asset: it is written to
`results/research/issue378/graph_coords.npz` with its own content digest and metadata. `assets/` binaries are
not modified.

Graph facts checked before dispatch: shape 9,922 x 9,922; symmetric (`(A - A.T).nnz == 0`); 230,728
directed entries; 115,364 undirected edges; 9 isolated nodes; degree min/max 0/835. These match
`metadata.json` (`nodes=9922`, `edges_undirected=115364`, degree max 835).

## 3. Stage2 tree state

At round start the top level held `TIGER_2018_finehop_rq` and `TIGER_2018_letter4_rq`.
`TIGER_2018_finehop_rq` (issue #376, closed) was moved to `_archive/TIGER_2018_finehop_rq`.
`TIGER_2018_letter4_rq` was left in place: another worker is actively advancing it for open issue #357
(its commit `8662ea410` landed during this round), and §1.0a forbids archiving a mechanism that is still
being advanced. The candidate for this issue was copied from the only frozen source,
`stage2_RQ-VAE/baseline/TIGER_2018_beh_rq`, with `ARM_NAME` and the issue mechanism changes only.

## 4. Interpreter / hardware

- Stage2 interpreter: `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`
  (`scipy 1.13.1`, `numpy 2.0.2`, `torch 2.8.0+cu128`, `sklearn 1.6.1`).
- Stage3 interpreter: `/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10`.
- Host: 4 x NVIDIA L40S, 46 GB each; `nvidia-smi` shows no compute process at round start.
- The formal layout is four-card DDP (`world_size=4`, per-rank batch 4096, global 16,384). A
  single-card run was first produced as a diagnostic and is not the formal evidence; the
  Stage3 launched from that diagnostic was stopped before any result.
- Existing warm daemon `tools/stage3/warm_daemon.py` was left untouched.

## 5. Faults

None at round start. The letter4 concurrent commit is not a fault: it is the active #357 mechanism and is
outside this issue's file boundary. No public component was modified.

## 6. Behavior-graph gate

`check_behavior_graph` returns `NOT_APPLICABLE`: the training tree reads only the hash-bound coordinate
target and does not build or read an adjacency. The one-time builder outside the tree reads the frozen
`assets/behavior_graph_2018/undirected.npz` (sha `21307d05…`) under `results/research/issue378/`; it never
reads `train.parquet` to construct edges and never touches the 2023 canonical graph. The obsolete behaviour
modules were deleted with the replaced term, so the tree no longer contains a behaviour-graph consumer.

