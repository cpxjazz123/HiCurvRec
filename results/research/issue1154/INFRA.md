# Issue #1154 infrastructure authorization (BUILD)

## Authorization quote

Issue #1154 body, “v60f 修复要求” item 1:

> **修复 Stage 2 导出路径并加 fail-fast 硬断言**

The export path is the public identity boundary
`tools/stage2_identity/export_check.py`, so this is the only authorized BUILD
change. The skill’s default is FROZEN; this issue explicitly names the export
path, so the mode is recorded as BUILD here and in `PROGRESS.json`.

## Modified public files

| file | sha256 |
|---|---|
| `tools/stage2_identity/export_check.py` | `b3211504a2c15fc0762dd89c0176f07e232d06aec3e78e0eb086da77a66e5272` |
| `tools/stage2_identity/tests/test_export_manifest_agreement.py` | `fddacb576e56ba920c72b92c7d0148175998e0b92a9209fc944407076ce3f828` |

The second change only repairs the test’s stale import after the earlier
`stage2_runtime -> stage2_identity` move; it does not change production behavior.

## Explicitly not modified

- `tools/stage2_runtime/`
- `tools/stage3_runtime/` and `stage3_T5Train/`
- `assets/`
- `CLAUDE.md`, skills, baseline trees
- no launcher, admission rule, or archive implementation
