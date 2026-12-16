"""Issue #1057: the active recip tree must build the v23 target in research mode."""
from pathlib import Path

TRAINER = Path(__file__).resolve().parents[1] / "train_rqvae.py"


def test_trainer_calls_the_kernel_and_forces_research_on():
    text = TRAINER.read_text(encoding="utf-8")
    assert "build_target=GK.build_target" in text
    assert "research_always_on=RESEARCH_ALWAYS_ON" in text
    assert "RESEARCH_ALWAYS_ON      = True" in text
    assert "import geokernel_v23_recip as GK" in text
