"""Stage3 must not start from a top-level SID with no immutable run generation.

The 2026-12 direct-launcher incidents produced a checkpoint with no run identity;
Stage3 ran, and the result could not be bound to an executed run.  This test pins
the earlier, cheap refusal in ``tool_stage3_start`` for a SID that is not in an
``_runs`` workspace.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
from tools.stage3_runtime import service as server

BASE = ROOT / "results" / "stage2_RQ-VAE"


def test_a_new_top_level_sid_is_refused_before_dispatch():
    folder = Path(tempfile.mkdtemp(prefix="generation_gate_", dir=BASE))
    sid = folder / "item_sids.json"
    sid.write_text(json.dumps({"1": [0, 1, 2], "2": [3, 4, 5]}), encoding="utf-8")
    try:
        with mock.patch.object(server, "stage3_export_gate",
                               return_value={"allow": True, "state": "STUB"}), \
             mock.patch.object(server, "record_sid_layers",
                               return_value={"passed": True}), \
             mock.patch.object(server, "stage3_sid_quality",
                               return_value={"allow": True, "collision": 0.0}), \
             mock.patch.object(server, "assert_clean_expected_sha",
                               return_value={"locked": True}):
            result = server.tool_stage3_start(str(sid), expected_sha="a" * 40)
    finally:
        shutil.rmtree(folder)
    assert result["started"] is False, result
    assert "immutable generation gate" in result["refused"], result
    assert "rebind_top_level_run" in result["refused"], result
