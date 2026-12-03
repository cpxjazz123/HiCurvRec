WARMUP_EPOCHS = 100
# Copied from the deterministic #550 curvdiff calibration on the same wedge
# target; these values are frozen and never optimized by Stage2.
CALIBRATED_CURVATURES = (-0.31871453, 0.62221783, 0.66094804, 0.64508620)
def effective_curvatures(epoch: int, device=None) -> torch.Tensor:
    """Zero-curvature start -> calibrated c* over the first 100 epochs."""
    factor = min(1.0, max(0.0, float(epoch)) / WARMUP_EPOCHS)
    return factor * torch.tensor(CALIBRATED_CURVATURES, dtype=torch.float32,
                                 device=device)


def curvature_scale(epoch: int) -> float:
    return min(1.0, max(0.0, float(epoch)) / WARMUP_EPOCHS)

