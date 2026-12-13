# Issue #1142 run log

- `INFRA_MODE=FROZEN`; documentation-only; no Stage2/SID/Stage3/Stage4/R2.
- Read frozen artifacts at commit `cfd833f74b`; no result file was modified.
- Generated `VARIANT_TABLE.json` / `.md` from the existing Stage3 result and
  test-final JSON files.
- `consistency_check.py`: 87 checks, 0 failed; `CONSISTENCY.json` pass.
- `SOURCE_MANIFEST.json` records the SHA-256 of every cited artifact.
- No new candidate tree; no training; no tuning; no replay; no seed rerun.
