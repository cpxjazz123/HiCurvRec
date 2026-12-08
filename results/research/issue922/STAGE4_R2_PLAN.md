# Issue #922 Stage4 / R2 checklist

## Stage3 必须产物(同一次 final test)
- `test_final.json` with `stage3_checkpoint_sha256`, `archive_binding_sha256`, `n_eval`, recalls
- `predictions/` per-user dumps
- `decode_trace.npz` + `decode_trace_manifest.json` + `decode_trace_shards/rank*.npz`
- `decode_trace_table.csv`
- `meta.json`

## Stage4
- `mcp__genrec_stage4_audit --arm TIGER_2018_graphwedge_geokernel_v33_rq --generation Dec-08-2026_17-51-09`
- Require `verdict=PASS`, `archive_ready=true`, `issues=[]`.

## R2
- `genrec_env/bin/python3.10 results/research/issue139/upload_stage3.py TIGER_2018_graphwedge_geokernel_v33_rq --generation Dec-08-2026_17-51-09`
- Six pieces; next number `446`; ledger updated.
