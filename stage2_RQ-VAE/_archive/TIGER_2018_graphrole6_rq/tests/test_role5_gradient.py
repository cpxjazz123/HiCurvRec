from pathlib import Path
from types import SimpleNamespace
import torch
from model.model import RQVAE

CFG = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3,
                      codebook_size=(256, 256, 256), codebook_dim=32, dropout=0.0,
                      beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                      sk_epsilon=0.003, sk_iters=50)


def test_q2_aux_forward_equals_selected_hard_code():
    model = RQVAE(CFG, in_dim=768)
    x = torch.randn(4, 768)
    _, _, _, _, _, levels, q2_aux = model(x, return_quantized=True, return_levels=True,
                                         return_q2_aux=True)
    assert torch.equal(q2_aux, levels[1])


def test_role_loss_reaches_encoder_and_only_second_codebook():
    torch.manual_seed(0)
    model = RQVAE(CFG, in_dim=768)
    x = torch.randn(4, 768, requires_grad=True)
    head = torch.nn.Linear(32, 5)
    target = torch.randn(4, 5)
    _, _, _, _, _, _, q2 = model(x, return_quantized=True, return_levels=True,
                                 return_q2_aux=True)
    loss = torch.nn.functional.smooth_l1_loss(head(q2), target)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.norm()) > 0.0
    grads = [layer.get_code_embs().grad for layer in model.rq.vq_layers]
    assert grads[1] is not None and torch.isfinite(grads[1]).all()
    assert float(grads[1].norm()) > 0.0
    assert grads[0] is None
    assert grads[2] is None
    used = model.rq.vq_layers[1]._distances(torch.zeros(1, 32))  # shape only
    # Unselected rows must have exactly zero gradient.
    nonzero_rows = (grads[1].abs().sum(dim=1) > 0)
    selected = model.rq.vq_layers[1]._distances(torch.zeros(1, 32)).argmin(dim=1)
    assert nonzero_rows.sum() <= 4
    assert grads[1].abs().sum() > 0


def test_zero_variance_columns_do_not_contribute_loss():
    torch.manual_seed(0)
    model = RQVAE(CFG, in_dim=768)
    x = torch.randn(3, 768)
    head = torch.nn.Linear(32, 5)
    target = torch.randn(3, 5)
    columns = torch.tensor([True, False, True, False, True])
    _, _, _, _, _, _, q2 = model(x, return_quantized=True, return_levels=True,
                                 return_q2_aux=True)
    loss = torch.nn.functional.smooth_l1_loss(head(q2)[:, columns], target[:, columns])
    loss.backward()
    grad = head.weight.grad
    assert torch.isfinite(grad).all()
    assert torch.all(grad[~columns] == 0)
