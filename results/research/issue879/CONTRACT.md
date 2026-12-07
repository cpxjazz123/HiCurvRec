# Issue #879 CONTRACT — camera-ready path/compliance audit (no training)

- issue: #879 (【图结构监督迭代】论文 Camera-Ready 路径与合规终审, 禁训)
- body sha256: f42f6ea8a4486e9e47c738e3bde93dde986d925fc601e74232944967b1240a43
- locked repo SHA: 62dc2686493d31f5fcffbf1be3d6c3fc467c93f7
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue879/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..878`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | scan the five motif code trees (.py) | all files, zero absolute paths | the trees | regex scan, per-file SHA-256 |
| C1a | scan paper/AE-facing files (.tex, .md, verify_reference.py, ae_verify_all.py) | zero absolute paths, zero secrets, zero hardcoded IPs | issue855..878 | regex scan |
| C1b | historical JSON machine paths classified separately | listed as audit-only, not runtime | issue dirs | JSON scan |
| C2 | `CAMERA_READY_CHECKLIST_V23.json/.md` | verdict CAMERA_READY + AE_READY=true | the scan + issue877 report | builder |
| C2b | `test_camera_ready.py` | re-scans every file and matches SHA-256 | checklist + files | pytest, read-only |

## Scope of changes

Only `results/research/issue879/**`.
