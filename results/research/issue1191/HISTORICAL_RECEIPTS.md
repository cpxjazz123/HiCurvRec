# Historical receipt paths

`.github/workflows/research-gates.yml` existed at commit
`83e8059048c18ad4fb2e7640bc709c5ba571aca3` but is intentionally absent from the
current HEAD. It is recorded under `MODULE_CHECKS.json` -> `historical`, not in
the current file list. Current-HEAD verification checks only tracked live files;
historical verification is explicit:

```bash
python3 tools/research/verify_receipts.py results/research/issue1191 --historical
```
