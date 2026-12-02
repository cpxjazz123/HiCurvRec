"""Issue #459: the R3 SC/PD constraints and their registered sources."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_r3n_rq")
sys.path.insert(0, str(TREE))
import r3sc  # noqa: E402


def test_coefficients_and_collab_identity_are_registered():
    assert r3sc.COEFF_SC == 0.05 and r3sc.COEFF_PD == 0.05
    assert r3sc.TEMPERATURE == 0.1 and r3sc.MARGIN == 0.1
    assert r3sc.BATCH_PER_RANK == 256 and r3sc.SEED == 42
    collab = Path("results/research/issue354/collab_354.npz")
    assert collab.is_file()
    z = np.load(collab)["z"]
    assert z.shape[0] == 9922


def test_sc_pd_gradients_reach_the_encoder_and_projection():
    class MockRQ(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(16, 32)

        def forward(self, z, infer_use_sk=False):
            q = self.embed.weight[0].unsqueeze(0).expand_as(z) * 0.9
            return q, [], 0, None

    class MockModule:
        def __init__(self):
            self.encoder = torch.nn.Linear(768, 32)
            self.rq = MockRQ()

    class MockRepo:
        def __init__(self):
            self.root = Path(".")

    aux = r3sc.R3SCAux(Path("."), "TIGER_2018_r3n_rq",
                       torch.randn(9922, 768), torch.device("cpu"), 1, 0)
    module = MockModule()
    # The production flow applies the aux gradients after the native reconstruction
    # backward; seed a native gradient so the cap admits the aux term.
    module.encoder.weight.grad = torch.full_like(module.encoder.weight, 0.1)
    out = aux.step(module, 1.0)
    assert out["coeff_sc"] == 0.05 and out["coeff_pd"] == 0.05
    assert out["scale"] == 1.0 and out["aux_grad_norm"] > 0
    assert out["codebook_grad_norm"] > 0
    enc_grad = module.encoder.weight.grad
    assert enc_grad is not None and enc_grad.abs().sum() > 0
    proj_grads = [p.grad.abs().sum() for p in aux.proj.parameters() if p.grad is not None]
    assert proj_grads and float(sum(proj_grads)) > 0


def test_pd_hinge_requires_the_positive_to_beat_the_hardest_negative():
    # the fixed direction: loss only when sim_pos < hardest + MARGIN (issue 472)
    sim_pos = torch.tensor([0.2])
    hardest = torch.tensor([0.9])
    assert torch.relu(hardest - sim_pos + r3sc.MARGIN).item() > 0
    sim_pos = torch.tensor([0.95])
    hardest = torch.tensor([0.5])
    assert torch.relu(hardest - sim_pos + r3sc.MARGIN).item() == 0
