# Issue #1198 run log

1. Audited receipts #1193-#1197 with `verify_receipts.py`, current HEAD.
2. Corrected #1195 candidate/counts and changed the host test to `skipif`.
3. Corrected #1193 SHA-gate count to 11.
4. Converted #1194 `.gitignore` to a historical snapshot at `bf348fc7c`.
5. Refreshed #1195 and #1197 changed hashes; re-verified #1196.
6. Final current and `--historical` verification: all five receipts OK.
7. No training, evaluation, SID export or replay.
