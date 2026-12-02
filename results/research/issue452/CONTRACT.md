# Issue #452 contract

- Mode: `BUILD` — the issue explicitly authorizes fixing the public MCP server.
- Scope: `tools/genrec-mcp/server.py` syntax/duplicate gate only.
- Required: remove the incomplete duplicate `stage3_sid_quality`, retain the
  complete fail-closed gate, add no-GPU parse and subprocess-stub tests.
- Forbidden: training, threshold/waiver changes, reverting #451.
