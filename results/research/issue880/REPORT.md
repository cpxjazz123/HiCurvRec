# Issue #880 REPORT — clean release manifest (no training)

## 1. Method

`build_release_manifest.py` assembles the release tree from the five K_geo v23 motif code trees and
every paper/AE file under issue855..879 with suffixes `.py .tex .pdf .png .md .json`. It excludes
`__pycache__` / `.pytest_cache` directories and compile intermediates (`.aux .log .out .pyc`), sorts
paths lexicographically, records bytes and SHA-256 per file, and computes `release_tree_digest` as
the SHA-256 of the concatenated `<sha256>  <path>\n` lines. `build()` is pure; `main()` writes the
JSON/Markdown pair.

## 2. Result

**379 files / 6,510,070 bytes**, `release_tree_digest =
b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b`. Upstream status:
AE_READY = true, CAMERA_READY = true. The manifest covers the six-page PDF and its source, the four
figure PDFs/PNGs, the 27-row external table, the 60-reference provenance, the camera-ready checklist
and all five `train_rqvae.py` trainers.

## 3. Verification

`test_release_manifest.py`: **4 passed** — two independent `build()` calls yield the identical digest
and entry list; every path exists with exact bytes/SHA-256; paths are sorted and unique; the digest
recomputes; no cache directory or compile intermediate is present; the required release artifacts and
upstream flags are present.
