"""Issue #990: COUNT_ONLY keeps beam metrics and drops every trace artifact."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY3 = "/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10"
TRAINER = REPO / "stage3_T5Train" / "train_HG-Rec.py"


def _run(code: str, env_extra: dict) -> subprocess.CompletedProcess:
    env = {**os.environ, **env_extra}
    env.pop("GENREC_COUNT_ONLY", None) if env_extra.get("GENREC_COUNT_ONLY") != "1" else None
    return subprocess.run([PY3, "-c", code], env=env, cwd=str(REPO), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)


def test_count_only_disables_trace_and_predictions_and_summary_math():
    code = f'''
import importlib.util, json, sys
sys.path.insert(0, {str(TRAINER.parent)!r})
spec = importlib.util.spec_from_file_location("trainer", {str(TRAINER)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert m.COUNT_ONLY is True
assert m.SID_PREDICTION_DUMP is False
assert m.RECORD_DECODE_TRACE is False
summary = m.layer_hit_summary({{"L1": 100, "L2": 40, "L3": 10, "full": 4}}, 200)
assert summary["L1_first_loss"] == 100 and summary["L2_given_L1"] == 0.4
assert summary["L3_given_L2"] == 0.25 and summary["full"] == 4
empty = m.layer_hit_summary({{"L1": 0, "L2": 0, "L3": 0, "full": 0}}, 10)
assert empty["L2_given_L1"] is None and empty["L3_given_L2"] is None
print("OK")
'''
    done = _run(code, {"GENREC_COUNT_ONLY": "1"})
    assert done.returncode == 0, done.stdout
    assert "OK" in done.stdout


def test_default_path_keeps_trace_and_predictions():
    code = f'''
import importlib.util, sys
sys.path.insert(0, {str(TRAINER.parent)!r})
spec = importlib.util.spec_from_file_location("trainer", {str(TRAINER)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert m.COUNT_ONLY is False
assert m.SID_PREDICTION_DUMP is True
assert m.RECORD_DECODE_TRACE is True
print("OK")
'''
    done = _run(code, {})
    assert done.returncode == 0, done.stdout
    assert "OK" in done.stdout


def test_count_only_overrides_launcher_per_user_dump():
    code = f'''
import importlib.util, sys
sys.path.insert(0, {str(TRAINER.parent)!r})
spec = importlib.util.spec_from_file_location("trainer", {str(TRAINER)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.PER_USER_DUMP = True
assert m.normalize_test_flags() is False
assert m.PER_USER_DUMP is False
print("OK")
'''
    done = _run(code, {"GENREC_COUNT_ONLY": "1"})
    assert done.returncode == 0, done.stdout
    assert "OK" in done.stdout
