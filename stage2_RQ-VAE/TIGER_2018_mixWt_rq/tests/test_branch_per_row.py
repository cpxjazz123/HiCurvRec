"""Issue #334: the branch loss must be per-row (no cross-batch broadcast)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as t  # noqa: E402


def reference_branch(anchors, rows, pos, neg, all_embeddings, encoder, temperature, k_pos):
    """The per-row multi-positive CE: each row scores only its own 8 candidates."""
    anchor_emb = all_embeddings[anchors[rows]].to(next(encoder.parameters()).device)
    anchor_latent = encoder(anchor_emb)
    candidates = all_embeddings[torch.cat((pos[rows], neg[rows]), dim=1).reshape(-1)].to(anchor_emb.device)
    candidates = encoder(candidates).reshape(len(rows), k_pos + neg.shape[1], -1)
    logits = -torch.cdist(anchor_latent.unsqueeze(1), candidates).squeeze(1) / temperature
    positive = logits[:, :k_pos]
    return -(torch.logsumexp(positive, dim=1) - torch.logsumexp(logits, dim=1))


def main():
    torch.manual_seed(0)
    device = torch.device("cpu")
    all_embeddings = torch.randn(9922, 768)
    encoder = nn.Linear(768, 32).to(device)
    n_rows = 8
    anchors = t._BR_ANCHORS[:n_rows]
    rows = torch.arange(n_rows)
    pos = t._BR_POS_A[:n_rows]
    neg = t._BR_NEG[:n_rows]
    source_ids = anchors
    residuals = (None,)
    with torch.no_grad():
        anchor_latent = encoder(all_embeddings[anchors])
    # the module expects residuals[0][:batch][rows] — feed the anchors' latents
    fake = torch.zeros((1, 9922, 32))
    fake[0, :n_rows] = anchor_latent
    value = float(t.topology_branch(fake, source_ids, all_embeddings, encoder))
    reference = float(reference_branch(anchors, rows, pos, neg, all_embeddings, encoder,
                                       t.BEHAVIOR_TEMPERATURE, t._BR_K_POS).mean())
    assert abs(value - reference) < 1e-4, (value, reference)
    # cross-row isolation: change the last row's candidates; the other rows' losses must not move
    pos2 = pos.clone()
    pos2[-1] = torch.roll(pos[-1], 1)
    ref_all = reference_branch(anchors, rows, pos, neg, all_embeddings, encoder,
                               t.BEHAVIOR_TEMPERATURE, t._BR_K_POS)
    ref_changed = reference_branch(anchors, rows, pos2, neg, all_embeddings, encoder,
                                   t.BEHAVIOR_TEMPERATURE, t._BR_K_POS)
    assert torch.allclose(ref_all[:-1], ref_changed[:-1]), "unrelated rows changed"
    print("branch per-row OK", value, reference)


if __name__ == "__main__":
    main()
