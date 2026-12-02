# Issue #452 diagnosis

## Observation

`ast.parse(tools/genrec-mcp/server.py)` failed at the duplicated prefix of
`stage3_sid_quality`: a bare `command,` and a detached `cwd=..., capture_output=...`
line appeared before the complete function body.

## Competing explanations

| ID | Explanation | Status | Evidence |
|---|---|---|---|
| H1 | A duplicate malformed definition was inserted and shadows the complete one at parse time | RESOLVED | parser error at the duplicate prefix; after removal the file parses and has one definition |
| H2 | A missing dependency causes an import-time failure | REFUTED | failure is `SyntaxError` before imports; system Python parses the fixed file |
| H3 | The gate's fail-closed behavior changed | REFUTED | stub tests: empty/malformed output still return `allow=False` |

## Fix

Removed the malformed duplicate; retained the complete function. Added
`tools/stage3/tests/test_genrec_server_syntax.py` with whole-file AST parse,
unique-definition, valid-JSON, empty-output and malformed-JSON cases.

## Evidence

- `python3 -m pytest tools/stage3/tests/test_genrec_server_syntax.py -q` -> 4 passed
- `python3 -c 'import ast,...'` parse success (test)
- commit `48dfb5700` (test) and `767512424` (fix)
