"""Issue #670: QINCo base tables are fitted by traditional residual KMeans.

The author first fits an independent conventional residual quantizer and then
writes its tables into QINCo; the conditional networks do not participate in
the base-codebook fit.  The candidate previously selected the subtraction
codeword through ``cond.candidate_vectors``, so the next level's KMeans input
depended on the untrained conditional network weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.layers import RQLayer  # noqa: E402
import train_rqvae as entry  # noqa: E402

TOLERANCE = 1e-6


def _traditional_tables(rq: RQLayer, latent: torch.Tensor):
    """Independent conventional RQ: KMeans, nearest base codeword, subtract."""
    tables = []
    residual = latent.detach().clone()
    for layer in rq.vq_layers:
        kmeans = KMeans(n_clusters=layer.n_embed, n_init="auto", random_state=42)
        centers = torch.tensor(
            kmeans.fit(residual.cpu().numpy()).cluster_centers_,
            dtype=torch.float32)
        tables.append(centers)
        index = torch.cdist(residual, centers).argmin(-1)
        residual = residual - centers[index]
    return tables, residual


def _old_tables(rq: RQLayer, latent: torch.Tensor):
    """The removed path: conditional candidates drive the subtraction."""
    tables = []
    residual = latent.detach().clone()
    for layer in rq.vq_layers:
        kmeans = KMeans(n_clusters=layer.n_embed, n_init="auto", random_state=42)
        centers = torch.tensor(
            kmeans.fit(residual.detach().cpu().numpy()).cluster_centers_,
            dtype=torch.float32)
        tables.append(centers)
        if layer.conditional:
            table = layer.cond.base.weight
            table.data.copy_(centers)
            vectors = layer.cond.candidate_vectors(residual)
            index = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1).argmin(-1)
            quant = vectors[torch.arange(residual.shape[0]), index]
        else:
            quant = centers[torch.cdist(residual, centers).argmin(-1)]
        residual = (residual - quant).detach()
    return residual


def _small_stack(seed: int = 101):
    from types import SimpleNamespace
    torch.manual_seed(seed)
    config = SimpleNamespace(
        codebook_num=3, codebook_dim=8, codebook_size=16, vq_type="qinco",
        beta=0.25, sk_epsilon=-1.0, sk_iters=-1, fix_code_embs=False,
        ema_decay=0.99)
    rq = RQLayer(config)
    latent = torch.randn(128, 8)
    return rq, latent


def _real_model(seed: int = 103):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    embeddings = torch.randn(512, 768)
    return model, embeddings


def test_init_matches_traditional_residual_kmeans():
    rq, latent = _small_stack()
    reference_tables, reference_residual = _traditional_tables(rq, latent)
    residual = rq.init_codebook(latent, torch.device("cpu"))
    residual_error = float((residual - reference_residual).abs().max())
    assert residual_error <= TOLERANCE, f"residual error {residual_error:.3e}"
    for level, (layer, reference) in enumerate(zip(rq.vq_layers, reference_tables)):
        table = layer.cond.base.weight if layer.conditional else layer.embed.weight
        error = float((table.detach() - reference).abs().max())
        assert error <= TOLERANCE, f"level {level} table error {error:.3e}"


def test_init_does_not_depend_on_the_conditional_network_weights():
    rq_a, latent = _small_stack(seed=103)
    rq_b, _ = _small_stack(seed=104)
    # Make the conditional networks differ while keeping the same input.
    with torch.no_grad():
        for layer in rq_b.vq_layers[1:]:
            layer.cond.base.weight.add_(0.5)
            layer.cond.proj.weight.mul_(0.5)
            for block in layer.cond.blocks:
                block.mlp[0].weight.mul_(0.25)
                block.mlp[2].weight.mul_(0.25)
    rq_a.init_codebook(latent, torch.device("cpu"))
    rq_b.init_codebook(latent, torch.device("cpu"))
    for level, (layer_a, layer_b) in enumerate(zip(rq_a.vq_layers, rq_b.vq_layers)):
        table_a = layer_a.cond.base.weight if layer_a.conditional else layer_a.embed.weight
        table_b = layer_b.cond.base.weight if layer_b.conditional else layer_b.embed.weight
        assert torch.allclose(table_a, table_b, atol=TOLERANCE), f"level {level}"


def test_old_init_path_depends_on_the_conditional_network():
    rq_a, latent = _small_stack(seed=105)
    rq_b, _ = _small_stack(seed=106)
    with torch.no_grad():
        for layer in rq_b.vq_layers[1:]:
            layer.cond.proj.weight.mul_(0.5)
    old_a = _old_tables(rq_a, latent)
    old_b = _old_tables(rq_b, latent)
    deviation = float((old_a - old_b).abs().max())
    assert deviation > TOLERANCE


def test_real_entry_writes_the_traditional_tables():
    model, embeddings = _real_model()
    with torch.no_grad():
        encoded = model.encoder(embeddings)
    reference_tables, reference_residual = _traditional_tables(model.rq, encoded)
    model.init_codebook(embeddings)
    for level, (layer, reference) in enumerate(zip(model.rq.vq_layers, reference_tables)):
        table = layer.cond.base.weight.detach() if layer.conditional else layer.embed.weight.detach()
        error = float((table - reference).abs().max())
        assert error <= TOLERANCE, f"level {level} table error {error:.3e}"
    # The forward path still runs after the init and the table is the one used.
    with torch.no_grad():
        output, _, _, tokens = model.rq(encoded)
    assert output.shape == encoded.shape
    assert torch.isfinite(output).all()


def test_real_entry_init_does_not_call_candidate_vectors():
    model, embeddings = _real_model(seed=107)
    for layer in model.rq.vq_layers[1:]:
        def _forbidden(*args, **kwargs):
            raise AssertionError("init must not call cond.candidate_vectors")
        layer.cond.candidate_vectors = _forbidden
    model.init_codebook(embeddings)
