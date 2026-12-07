# REPRODUCE_GUIDE_V23 — end-to-end read-only reproduction of the K_geo v23 five-motif series

This guide lets an external reviewer reproduce, verify and (if desired) retrain the five K_geo v23
arms. It is generated from `results/research/issue859/FINAL_AUDIT_INDEX.json`; every path and SHA
below is checked by `results/research/issue860/test_reproduce_guide.py`.

**No training is performed by the verification steps.** Training commands are given only for an
authorised full rerun.

## 1. Environment

- Repository root: the directory containing `stage2_RQ-VAE/`, `results/` and
  `stage1_GeneEmbedding/output_2018/sentence_t5.npy`.
- Stage2 / mechanism tests: `genrec_env_v2` (Python 3.9).
- Stage0/Stage1/Stage3: `genrec_env` (Python 3.10).
- MCP servers: system `python3` (stdlib only).
- Four CUDA devices for a full rerun; verification needs no GPU.

## 2. Frozen arms (from FINAL_AUDIT_INDEX.json)

| motif | arm directory | Git SHA | target sha12 | SID sha12 | checkpoint sha12 | Stage4 audit | R2 | hits@10 |
|---|---|---|---|---|---|---|---|---|
| wedge | TIGER_2018_graphwedge_geokernel_v22_rq | `5ba9ae1218` | `59a717cc079a` | `f7d1faf4dc33` | `68efd9ce7f13` | `audit_20261207T131253Z` | `428` | 2497 |
| m4 | TIGER_2018_graphm4_geokernel_v20_rq | `94caa70ce9` | `7fbf2a332130` | `4982fe4a2dea` | `a40d50a16e07` | `audit_20261207T113332Z` | `425` | 2372 |
| m3 | TIGER_2018_graphm3_geokernel_v23_rq | `a628e57d0d` | `d9ae32121a5c` | `2dde0aa605a1` | `aeb1bfc43592` | `audit_20261207T142207Z` | `431` | 2414 |
| recip | TIGER_2018_graphrecip_geokernel_v23_rq | `967e3b6238` | `e662d6d174a6` | `c321a59e24e4` | `055de36f584b` | `audit_20261207T145532Z` | `432` | 2289 |
| ffl | TIGER_2018_graphffl_geokernel_v23_rq | `a29c6a4015` | `e2db5b2807ce` | `0679167b04ac` | `3e815650f32b` | `audit_20261207T153214Z` | `433` | 2292 |

Each arm directory lives under `stage2_RQ-VAE/`; its model must be byte-identical to the
`graphcoord/` source baseline of the same motif.

## 3. Verify the frozen model trees (no GPU)

```bash
python3 - <<'PY'
import hashlib, pathlib
root = pathlib.Path('.')
pairs = {
    'TIGER_2018_graphwedge_geokernel_v22_rq': 'graphwedge_rq',
    'TIGER_2018_graphm4_geokernel_v20_rq': 'graphm4_rq',
    'TIGER_2018_graphm3_geokernel_v23_rq': 'graphm3_rq',
    'TIGER_2018_graphrecip_geokernel_v23_rq': 'graphrecip_rq',
    'TIGER_2018_graphffl_geokernel_v23_rq': 'graphffl_rq',
}
for arm, src in pairs.items():
    for f in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        a = hashlib.sha256((root/'stage2_RQ-VAE'/arm/'model'/f).read_bytes()).hexdigest()
        b = hashlib.sha256((root/'stage2_RQ-VAE/graphcoord'/f'TIGER_2018_{src}'/'model'/f).read_bytes()).hexdigest()
        assert a == b, (arm, f)
print('model/*.py 20/20 identical')
PY
```

## 4. Verify the single shared operator offline (no GPU)

The reference implementation and its tests live in `results/research/issue855`:

```bash
genrec_env_v2/bin/python3.9 results/research/issue855/verify_reference.py
genrec_env_v2/bin/python3.9 results/research/issue855/crosscheck.py
genrec_env_v2/bin/python3.9 -m pytest results/research/issue855/test_verify_v23.py -q
```

`verify_reference.py` recomputes all five frozen kernel weight vectors and target coordinates from
one shared formula; expected: weights vs arm `0.0`, distribution vs identity `0.0`, Procrustes
`2.42e-8..2.52e-8`. `crosscheck.py` re-validates the ledger (SID/target/test-final/checkpoint/
Stage4/R2/replay) and the 20 model files.

The paper package checks add:

```bash
genrec_env_v2/bin/python3.9 -m pytest results/research/issue857/test_package.py -q
genrec_env_v2/bin/python3.9 -m pytest results/research/issue858/test_latex.py -q
genrec_env_v2/bin/python3.9 -m pytest results/research/issue859/test_final_package.py -q
```

## 5. Full rerun (only with the standing GPU authorisation; not performed here)

Stage2, four ranks, frozen recipe — global batch 4096, per-rank 1024, 1000 epochs, seed 42:

```bash
# MCP route (records the run, runs the smoke check first, then the contract epochs)
#   stage2_start(tree="stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq")
#   stage2_status(...); stage2_stop(...)
# CLI route: tools/research/stage2/launcher.py::launch (port base 50202, world_size=4)
```

C3 SID admission (hard gate: three-code collision < 0.4):

```bash
genrec_env_v2/bin/python3.9 tools/research/stage2/sid_quality.py \
    results/stage2_RQ-VAE/_runs/<run_id>/<arm>/result/item_sids.json
```

Stage3, four ranks, frozen protocol — 150 epochs, seed 42, beam 20, in-test trace:

```bash
#   stage3_start(item_sids="results/stage2_RQ-VAE/_runs/<run_id>/<arm>/result/item_sids.json")
#   stage3_status(...)
```

Stage4 audit and R2 archive:

```bash
#   stage4_audit(arm="<arm>", generation="<Dec-.. run>")
genrec_env_v2/bin/python3.9 results/research/issue139/upload_stage3.py <arm> --generation <run>
```

## 6. Expected results

| motif | baseline | v23 hits@10 | R@10 | first L1/L2/L3/full |
|---|---|---|---|---|
| wedge | 2451 | 2497 | 0.100799 | 12474/7727/1268/806 |
| m4 | 2306 | 2372 | 0.095753 | 12419/7964/1308/709 |
| m3 | 2301.33 (3 seeds) | 2414 | 0.097449 | 12292/8174/1047/845 |
| recip | 2234.33 (3 seeds) | 2289 | 0.092403 | 12681/7343/1674/785 |
| ffl | 2279.00 (3 seeds) | 2292 | 0.092524 | 13600/7493/691/696 |

The final evidence index is `results/research/issue859/FINAL_AUDIT_INDEX.json`; the paper tables are
`results/research/issue858` and the section draft is `results/research/issue859/PAPER_SECTION_DRAFT.md`.

<!-- REPRODUCE-MANIFEST
{
  "schema": "genrec.issue860.manifest/1",
  "arms": {
    "graphwedge": "TIGER_2018_graphwedge_geokernel_v22_rq",
    "graphm4": "TIGER_2018_graphm4_geokernel_v20_rq",
    "graphm3": "TIGER_2018_graphm3_geokernel_v23_rq",
    "graphrecip": "TIGER_2018_graphrecip_geokernel_v23_rq",
    "graphffl": "TIGER_2018_graphffl_geokernel_v23_rq"
  },
  "paths": [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/model/model.py",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/model/model.py",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/model/model.py",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/model/model.py",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/model/model.py",
    "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/model/model.py",
    "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq/model/model.py",
    "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq/model/model.py",
    "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq/model/model.py",
    "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/model/model.py",
    "results/research/issue855/verify_reference.py",
    "results/research/issue855/crosscheck.py",
    "results/research/issue855/test_verify_v23.py",
    "results/research/issue857/test_package.py",
    "results/research/issue858/test_latex.py",
    "results/research/issue859/test_final_package.py",
    "results/research/issue859/FINAL_AUDIT_INDEX.json",
    "results/research/issue859/PAPER_SECTION_DRAFT.md",
    "results/research/issue139/upload_stage3.py",
    "tools/research/stage2/sid_quality.py",
    "tools/research/stage2/launcher.py",
    "tools/research/stage2/contract.py"
  ]
}
-->
