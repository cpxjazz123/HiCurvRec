
# Issue #354 group 7 (R3-VAE): reference-vector guided selection with top-K weighted residual updates.
import torch as _t
import torch.nn.functional as _F

R3_TOP_K = 4
R3_TAU = 0.1


class R3VQLayer(VQLayer):
    def __init__(self, codebook_size, codebook_dim, beta=0.25, sk_epsilon=-1.0, sk_iters=-1):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters)
        self.ref = _t.nn.Parameter(_t.randn(codebook_dim) / (codebook_dim ** 0.5))

    def scores(self, latent):
        emb = self.get_code_embs()
        return -((latent.unsqueeze(1) - emb.unsqueeze(0)) * self.ref).pow(2).sum(-1)

    def forward(self, x, infer_use_sk=False):
        latent = x.view(-1, self.dim)
        score = self.scores(latent)
        embed_ind = _t.argmax(score, dim=-1)
        k = min(R3_TOP_K, self.n_embed)
        top = _t.topk(score, k, dim=-1)
        w = _F.softmax(top.values / R3_TAU, dim=-1)
        picked = (self.get_code_embs()[top.indices] * w.unsqueeze(-1)).sum(1).view(x.shape)
        quant_loss = _F.mse_loss(picked, x.detach()) + self.beta * _F.mse_loss(x, picked.detach())
        x_q = x + (picked - x).detach()
        return x_q, quant_loss, 0.0, embed_ind.view(*x.shape[:-1])


class R3RQLayer(RQLayer):
    def __init__(self, config):
        super().__init__(config)
        self.vq_layers = _t.nn.ModuleList([
            R3VQLayer(layer.n_embed, layer.dim, layer.beta,
                      layer.sk_epsilon if layer.use_sk else -1.0, layer.sk_iters if layer.use_sk else -1)
            for layer in self.vq_layers
        ])
