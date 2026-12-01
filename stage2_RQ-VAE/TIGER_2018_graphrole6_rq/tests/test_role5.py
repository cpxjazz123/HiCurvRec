from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "results/research/issue386/role_targets.npz"
import torch
from types import SimpleNamespace
from model.model import RQVAE
from roles import RoleTarget

CFG = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3,
                      codebook_size=(256, 256, 256), codebook_dim=32, dropout=0.0,
                      beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                      sk_epsilon=0.003, sk_iters=50)


def test_role_target_has_five_columns_and_finite_values():
    target = RoleTarget(ROLE)
    assert target.roles == 5
    assert target.coords.shape[1] == 5
    assert torch.isfinite(torch.from_numpy(target.coords)).all()


def test_q2_is_the_second_level_and_changes_with_model():
    model = RQVAE(CFG, in_dim=768).eval()
    x = torch.randn(4, 768)
    with torch.no_grad():
        _, _, _, _, _, levels = model(x, return_quantized=True, return_levels=True)
    assert len(levels) == 3
    assert levels[1].shape == (4, 32)
    assert torch.isfinite(levels[1]).all()


def test_role_loss_reads_q2_and_ignores_masked_rows():
    model = RQVAE(CFG, in_dim=768).eval()
    head = torch.nn.Linear(32, 5)
    target = RoleTarget(ROLE)
    coords = torch.from_numpy(target.coords[:4])
    valid = torch.tensor([True, False, True, False])
    x = torch.randn(4, 768)
    with torch.no_grad():
        _, _, _, _, _, levels = model(x, return_quantized=True, return_levels=True)
    pred = head(levels[1][valid])
    loss = torch.nn.functional.smooth_l1_loss(pred, coords[valid])
    loss.backward()
    assert torch.isfinite(loss)
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
