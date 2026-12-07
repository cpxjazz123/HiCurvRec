# CAMERA_READY_CHECKLIST_V23 — path and compliance audit

Repo SHA `5d688441124d334641e635768f2aca7cf4d0dd98`

**Verdict: CAMERA_READY** · **AE_READY = true** (11 suites / 41 passed).

## Primary scan

| scope | files | absolute paths | secrets | hardcoded IPs |
|---|---:|---:|---:|---:|
| motif code (`*.py`, five K_geo v23 trees) | 104 | 0 | 0 | 0 |
| paper `*.tex` (issue855..878) | 12 | 0 | 0 | 0 |
| paper `*.md` (issue855..878) | 132 | 0 | 0 | 0 |
| AE scripts (`verify_reference.py`, `ae_verify_all.py`) | 2 | 0 | 0 | 0 |

Total primary hits: **0 absolute path**, **0 secret**, **0 IP**. PDFs are compiled from the scanned .tex sources; the five train_rqvae.py trainers are in motif_code.

Full per-file manifest (path, bytes, SHA-256 and zero-hit counts) is in `CAMERA_READY_CHECKLIST_V23.json`.

## Historical JSON machine paths (audit-only, not runtime)

| file | lines with absolute paths | classification |
|---|---:|---|
| `results/research/issue857/REPRODUCIBILITY_MANIFEST.json` | 5 | historical_audit_only |
| `results/research/issue868/REFERENCE_PROVENANCE_V23.json` | 60 | historical_audit_only |

These JSONs record raw `test_final`/`sid_path` values from earlier runs; they are read-only audit fields and are not consumed as runtime paths by any paper or AE entry.
