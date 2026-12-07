# Issue #885 REPORT — final 422-file tarball check (no training)

## 1. Method

`verify_release_tarball_final.py` reads the issue884 final manifest and builds, entirely in memory,
a deterministic `tar.gz`: PAX tar with lexicographically sorted paths, `mtime=0`, `uid=gid=0`, empty
`uname/gname`, `mode=0644`, wrapped by gzip with `mtime=0`. It builds the stream twice, compares the
bytes, re-opens it as a tar, re-hashes every member, recomputes the tree digest and checks the
issue875 PDF hash. No archive is written.

## 2. Result

- archive: **2,522,123 bytes**, SHA-256
  `84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91`, byte-identical across two builds;
- **422/422 files restored** with exact SHA-256; recomputed digest
  `6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543` equals the manifest; zero
  mismatched or extra members and zero absolute/cache member paths;
- PDF `4c129a50…` preserved; metadata `mtime=0`, `uid/gid=0`, empty owner names, `mode 0644`;
- verdict `DETERMINISTIC_MATCH`, `tarball_written=false`.

## 3. Verification

`test_release_tarball_final.py`: **4 passed** — byte-identical builds, all 422 hashes and the tree
digest, member paths/metadata, PDF hash, and no archive file in the repository.
