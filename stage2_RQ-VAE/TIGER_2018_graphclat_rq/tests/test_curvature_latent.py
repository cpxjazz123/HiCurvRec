import torch
from types import SimpleNamespace
from model.model import RQVAE

CFG = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3,
                      codebook_size=(256, 256, 256), codebook_dim=32, dropout=0.0,
                      beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                      sk_epsilon=0.003, sk_iters=50)


def test_zero_initialised_curvature_projection_preserves_encoder_output():
    model = RQVAE(CFG, in_dim=768).eval()
    x = torch.randn(5, 768)
    ids = torch.arange(5)
    with torch.no_grad():
        assert torch.equal(model.encode(x, ids), model.encoder(x))
        assert model.curvature_features.shape == (9922, 2)


def test_curvature_projection_has_gradients_and_changes_with_ids():
    model = RQVAE(CFG, in_dim=768)
    model.curvature_proj.weight.data.normal_()
    model.curvature_proj.bias.data.normal_()
    x = torch.randn(4, 768)
    ids = torch.tensor([0, 10, 20, 30])
    encoded = model.encode(x, ids)
    encoded.sum().backward()
    assert model.curvature_proj.weight.grad is not None
    assert torch.isfinite(model.curvature_proj.weight.grad).all()
    with torch.no_grad():
        other = model.encode(x, torch.tensor([1, 11, 21, 31]))
    assert not torch.allclose(encoded.detach(), other)
