Issue #1192 is complete.

Local gates are now version-controlled under `.githooks/` and fail closed when
`core.hooksPath` is not `.githooks`. `tools/research/generate_receipt.py` is the
single receipt entry point; it runs one pytest, derives all numeric evidence
from the canonical `.txt` log, writes both manifests, stages the files and
calls `verify_receipts.py`. The hook suite also runs the export/SHA gates and a
candidate copy with no host assets, so a missing `skipif` fails locally. Stage2
startup validates `export_contract.check_tree` before source freezing.

`verify_receipts.py --historical` checks declared historical paths against the
recorded commit while current-HEAD verification ignores only those declared
historical paths. `.github/workflows/` has been removed. No training,
evaluation, Stage2/3/4, R2, replay, rerank or postprocess was run.
