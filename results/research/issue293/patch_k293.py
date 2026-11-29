"""Issue #293: patch the candidate tree — per-graphlet-type curvature in the Sinkhorn cost.

Copy source: stage2_RQ-VAE/baseline/TIGER_2018_beh_rq (Euclidean behaviour contrast, 1000 epochs).
Single mechanism change: when the assignment runs through the Sinkhorn branch, the cost matrix is
the per-role curvature distance (the item's role κ from ``results/research/issue293/roles_2018.npz``,
the asinh ball distance from ``model/r48k_geometry``); every other branch stays the frozen baseline
(the module-level ``ROLE_KAPPA`` is None outside the training/export call sites).
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WT = REPO / "stage2_RQ-VAE" / "TIGER_2018_rgeo_rq"

LAYERS_GLOBAL = '''# Issue #293: per-item role curvature for the Sinkhorn assignment cost. ``None`` keeps the
# frozen Euclidean cost of every branch; the trainer sets it per batch (and per pair batch).
ROLE_KAPPA: torch.Tensor | None = None
'''

LAYERS_BRANCH = '''    def _role_cost(self, latent: torch.Tensor) -> torch.Tensor:
        """The [B, K] per-role curvature cost: rows grouped by their role curvature.

        Closed form of the asinh ball distance on the squared distance, so no [B, K, D]
        tensor is materialised (the role table has only a handful of distinct curvatures).
        """
        from model import r48k_geometry as geometry
        device = latent.device
        kappa_rows = ROLE_KAPPA.reshape(-1).to(device=device, dtype=torch.float64)
        code_embs = self.get_code_embs().to(torch.float64)
        dim = latent.shape[1]
        columns = code_embs.shape[0]
        latent64 = latent.to(torch.float64)
        cost = torch.empty((latent.shape[0], columns), dtype=torch.float64, device=device)
        for value in torch.unique(kappa_rows).tolist():
            rows = torch.nonzero(kappa_rows == value, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            kappa = torch.tensor(value, dtype=torch.float64, device=device)
            p = geometry.project_to_ball(latent64[rows], kappa.reshape(1, 1))
            q = geometry.project_to_ball(code_embs, kappa.reshape(1, 1))
            p2 = p.pow(2).sum(-1, keepdim=True)
            q2 = q.pow(2).sum(-1, keepdim=True)
            sq = (p2 + q2.t() - 2.0 * p @ q.t()).clamp_min(0.0)
            eps = torch.finfo(torch.float64).eps * torch.maximum(
                torch.maximum(p2, q2.t()), torch.ones_like(sq))
            kp = (p2 * kappa).clamp(max=1.0 - geometry.BALL_EPS)
            kq = (q2 * kappa).clamp(max=1.0 - geometry.BALL_EPS).t()
            denominator = torch.sqrt((1.0 - kp).clamp_min(eps) * (1.0 - kq).clamp_min(eps))
            argument = torch.sqrt(kappa) * torch.sqrt(sq + eps) / denominator
            cost[rows] = (2.0 / torch.sqrt(kappa)) * torch.asinh(argument)
        return cost.to(latent.dtype)

    def _indices(self, distances: torch.Tensor, infer_use_sk: bool,
                 latent: torch.Tensor | None = None) -> torch.Tensor:
        if (self.training and self.use_sk) or (self.use_sk and infer_use_sk):
            cost = distances
            if ROLE_KAPPA is not None and latent is not None and ROLE_KAPPA.numel() == latent.shape[0]:
                cost = self._role_cost(latent)
            centered = self.center_distance(cost).double()
            q = self.sinkhorn(centered, self.sk_epsilon, self.sk_iters)
            if torch.isnan(q).any() or torch.isinf(q).any():
                raise RuntimeError("Sinkhorn assignment returned NaN or infinity.")
            return torch.argmax(q, dim=-1)
        return torch.argmin(distances, dim=-1)
'''

TRAINER_INIT = '''# Issue #293: the per-item role curvature table (results/research/issue293/build_roles.py).
ROLE_TABLE = REPO_ROOT / "results" / "research" / "issue293" / "roles_2018.npz"
'''

TRAINER_SETUP = '''    # Issue #293: the role-curvature table, aligned with the embedding rows.
    _roles = np.load(ROLE_TABLE)
    ROLE_KAPPA_TABLE = torch.from_numpy(_roles["kappa"].astype(np.float32))
    train_ids_tensor = torch.from_numpy(train_ids)
    if len(ROLE_KAPPA_TABLE) != len(all_embeddings):
        raise ValueError("role table does not match the embedding rows")
'''


def patch() -> None:
    layers = WT / "model" / "layers.py"
    text = layers.read_text()
    anchor = "import torch.nn.functional as F\n"
    assert anchor in text
    text = text.replace(anchor, anchor + "\n" + LAYERS_GLOBAL, 1)
    old_indices = '''    def _indices(self, distances: torch.Tensor, infer_use_sk: bool) -> torch.Tensor:
        if (self.training and self.use_sk) or (self.use_sk and infer_use_sk):
            centered = self.center_distance(distances).double()
            q = self.sinkhorn(centered, self.sk_epsilon, self.sk_iters)
            if torch.isnan(q).any() or torch.isinf(q).any():
                raise RuntimeError("Sinkhorn assignment returned NaN or infinity.")
            return torch.argmax(q, dim=-1)
        return torch.argmin(distances, dim=-1)'''
    assert old_indices in text
    text = text.replace(old_indices, LAYERS_BRANCH.rstrip("\n"), 1)
    old_call = "        embed_ind = self._indices(cost, infer_use_sk)\n        onehot = F.one_hot(embed_ind, self.n_embed)"
    assert old_call in text
    text = text.replace(old_call,
                        "        embed_ind = self._indices(cost, infer_use_sk, latent)\n        onehot = F.one_hot(embed_ind, self.n_embed)",
                        1)
    # the EMA/SimVQ variants call _indices too; pass the latent there as well
    text = text.replace("        embed_ind = self._indices(self._distances(latent), infer_use_sk)",
                        "        embed_ind = self._indices(self._distances(latent), infer_use_sk, latent)")
    layers.write_text(text)
    print("patched", layers.relative_to(REPO))

    trainer = WT / "train_rqvae.py"
    text = trainer.read_text()
    assert 'ARM_NAME = "TIGER_2018_beh_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_beh_rq"', 'ARM_NAME = "TIGER_2018_rgeo_rq"', 1)
    text = text.replace('ARM_VARIANT = "R48C0A"', 'ARM_VARIANT = "RGEO2018"', 1)
    anchor = "GRADIENT_CLIP_NORM  = 1.0"
    assert anchor in text
    text = text.replace(anchor, TRAINER_INIT + "\n" + anchor, 1)
    old_setup = '''    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]'''
    assert old_setup in text
    text = text.replace(old_setup, old_setup + "\n" + TRAINER_SETUP, 1)
    # the item dataset yields the positions so the batch carries its role curvature
    old_dataset = "    train_dataset = TensorDataset(train_embeddings)"
    assert old_dataset in text
    text = text.replace(old_dataset,
                        "    train_positions = torch.arange(len(train_ids), dtype=torch.int64)\n    train_dataset = TensorDataset(train_embeddings, train_positions)", 1)
    old_loop = "        for (batch,) in loader:"
    assert old_loop in text
    text = text.replace(old_loop,
                        "        for (batch, positions) in loader:\n            from model import layers as _layers\n            _layers.ROLE_KAPPA = ROLE_KAPPA_TABLE[train_ids_tensor[positions]]", 1)
    # the pair stream's residual trace must see its own items' role curvature
    old_pairs = '''            residuals = _residuals_with_trace(raw_module, pair_batch)'''
    assert old_pairs in text
    text = text.replace(old_pairs,
                        '''            from model import layers as _layers
            _layers.ROLE_KAPPA = ROLE_KAPPA_TABLE[
                torch.cat((source_ids.cpu(), target_ids.cpu()))]
            residuals = _residuals_with_trace(raw_module, pair_batch)''', 1)
    trainer.write_text(text)
    print("patched", trainer.relative_to(REPO))


if __name__ == "__main__":
    patch()
