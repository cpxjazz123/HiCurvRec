# Issue #881 REPORT — release tarball consistency check (no training)

## 1. Method

`verify_release_tarball.py` reads `issue880 RELEASE_MANIFEST_V23.json` and builds the archive in
memory (`tarfile` PAX, `BytesIO`) with sorted paths, `mtime=0`, `uid=gid=0`, empty `uname/gname` and
`mode=0644`. It builds twice, hashes both streams, re-opens the stream as a tar, re-hashes every
member and recomputes `release_tree_digest` from the extracted bytes. No archive is written to disk.

## 2. Result

- tar stream: **6,809,600 bytes**, SHA-256
  `8d043ad7020fb68366dab25fe3928c1aacc5a86efdb1edeff32eb3c829e402ef`, identical across two builds;
- **379/379 files restored with exact SHA-256**, recomputed digest
  `b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b` equals the manifest and the
  pinned value; zero mismatched or extra members;
- metadata: `mtime=0`, `uid/gid=0`, `uname/gname` empty, `mode 0644`, paths sorted;
- verdict `DETERMINISTIC_MATCH`, `tarball_written=false`.

## 3. Verification

`test_release_tarball.py`: **4 passed** — byte-identical builds, every member re-hashed and the tree
digest recomputed, fixed metadata and sorted order, and no `.tar/.gz/.tgz` archive in the repository.
