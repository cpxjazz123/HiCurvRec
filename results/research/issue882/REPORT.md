# Issue #882 REPORT — final sign-off certificate (no training)

## 1. Method

`build_final_signoff.py` aggregates six milestones from the frozen evidence, re-computing the key
values instead of copying prose:

1. five-motif chain: hits from issue857, R2 ids from issue859, Stage4 verdict flags and ledger
   status from issue855;
2. shared operator: kernel weight/identity errors, zero-curvature/PSD invariants and the 20
   `model/*.py` match flags from issue855;
3. refutations: 29 rows from issue863, split into the 17 three-stage hypotheses and 12 history rows;
4. paper: the issue875 PDF SHA-256, the eight issue873 figure files and the 27 issue869 rows;
5. AE: issue877 `AE_READY`, suite/test/failure counts;
6. compliance and release: issue879 CAMERA_READY/250/0 hits, issue880 379 files and tree digest,
   issue881 tar stream SHA-256, bytes and restore verdict.

## 2. Result

**FINAL_SIGNOFF_PASS = true**, all six milestones PASS:
hits 2497/2372/2414/2289/2292 with R2 428/425/431/432/433 and Stage4 PASS; kernel error 0.0 with
20/20 model files; 17/17 three-stage hypotheses REFUTED; PDF `4c129a50…`, 4 figure pairs, 27
external rows; AE_READY 11 suites/41 passed; CAMERA_READY 250 files/0 leaks; release 379 files
`b09723bb…`; tar `8d043ad7…` / 6,809,600 bytes / `DETERMINISTIC_MATCH`.

**Evidence correction:** the 29-row matrix is not "29 all refuted". It contains 17 three-stage
hypotheses (midstream/downstream/upstream), all REFUTED, plus 12 history-stage diagnostic rows of
which 6 are SUPPORTED findings reused in the design and 6 are refuted variants. The certificate
records this breakdown explicitly rather than repeating the inaccurate blanket claim.

## 3. Verification

`test_final_signoff.py`: **6 passed** — every milestone value is re-read from its source JSON/file
and compared exactly (including the 20 model match flags, the 29/17/6 refutation split, the PDF and
tar hashes, and the release digests).
