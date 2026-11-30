
# Issue #354 group 9 (Rotation Trick): hard forward with a rotation/scaling backward proxy.
import torch as _t
import torch.nn.functional as _F


class _RotationSTE(_t.autograd.Function):
    @staticmethod
    def forward(ctx, x, xq):
        xn = x.norm(dim=-1, keepdim=True)
        qn = xq.norm(dim=-1, keepdim=True)
        safe = qn > 1e-8
        u = xq / qn.clamp_min(1e-8)
        v = x / xn.clamp_min(1e-8)
        w = u - v
        ww = (w * w).sum(-1, keepdim=True).clamp_min(1e-8)
        scale = xn / qn.clamp_min(1e-8)
        ctx.save_for_backward(x, xq, w, ww, scale, safe)
        return xq

    @staticmethod
    def backward(ctx, grad):
        x, xq, w, ww, scale, safe = ctx.saved_tensors
        proj = (grad * w).sum(-1, keepdim=True)
        g_x = (grad - 2 * proj * w / ww) * scale
        g_x = _t.where(safe, g_x, grad)
        return g_x, _t.zeros_like(xq)


class RotationVQLayer(VQLayer):
    def forward(self, x, infer_use_sk=False):
        latent = x.view(-1, self.dim)
        cost = self._distances(latent)
        embed_ind = self._indices(cost, infer_use_sk)
        xq = _F.embedding(embed_ind, self.get_code_embs()).view(x.shape)
        x_q = _RotationSTE.apply(x, xq)
        quant_loss = _F.mse_loss(x_q, x.detach()) + self.beta * _F.mse_loss(x, x_q.detach())
        return x_q, quant_loss, 0.0, embed_ind.view(*x.shape[:-1])


class RotationRQLayer(RQLayer):
    def __init__(self, config):
        super().__init__(config)
        self.vq_layers = _t.nn.ModuleList([
            RotationVQLayer(layer.n_embed, layer.dim, layer.beta,
                            layer.sk_epsilon if layer.use_sk else -1.0, layer.sk_iters if layer.use_sk else -1)
            for layer in self.vq_layers
        ])
