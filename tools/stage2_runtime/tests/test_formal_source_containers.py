from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.stage2_runtime.run_workspace import is_formal_source


def test_archived_grouped_arms_are_not_formal_sources(tmp_path):
    root = tmp_path / "stage2_RQ-VAE"
    assert is_formal_source(tmp_path, root / "ARM")
    assert is_formal_source(tmp_path, root / "reproduce" / "ARM")
    assert is_formal_source(tmp_path, root / "baseline" / "ARM")
    assert not is_formal_source(tmp_path, root / "_archive" / "kgeo_v23_unified" / "ARM")
    assert not is_formal_source(tmp_path, root / "graphcoord" / "ARM")
    assert not is_formal_source(tmp_path, tmp_path / "elsewhere" / "ARM")
