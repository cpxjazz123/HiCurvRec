import torch
from roles import element_mask


def test_per_bucket_mask_only_keeps_nonzero_variance_elements():
    bucket = torch.tensor([0, 1, 1])
    bucket_sd = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    valid = torch.tensor([True, True, False])
    mask = element_mask(bucket, bucket_sd, valid, torch.tensor([0, 1, 2]))
    expected = torch.tensor([[False, True], [True, False], [False, False]])
    assert torch.equal(mask, expected)


def test_empty_mask_is_differentiable_zero():
    bucket = torch.tensor([0])
    bucket_sd = torch.tensor([[0.0, 0.0]])
    valid = torch.tensor([True])
    mask = element_mask(bucket, bucket_sd, valid, torch.tensor([0]))
    pred = torch.randn(1, 2, requires_grad=True)
    loss = (pred * mask).sum()
    loss.backward()
    assert float(loss) == 0.0
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad, torch.zeros_like(pred.grad))
