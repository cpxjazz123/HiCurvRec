"""Issue #290 C2/C7/C14: verify the restored r48k2's behaviour sampling, loss and gradient routing.

Read-only diagnostics on real training data (no training): the TransitionPairs census, the frozen
loss value with GEOMETRY ON/OFF, and the behaviour gradient / one-step parameter update of the
encoder and the three codebooks.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / 'stage2_RQ-VAE' / 'TIGER_r48k2_rq'
sys.path.insert(0, str(TREE))
import train_rqvae as R  # noqa: E402
from model import RQVAE  # noqa: E402
from model import r48k_geometry as GEOM  # noqa: E402

OUT = Path(__file__).resolve().parent / 'VERIFY_ORIGINAL.json'
torch.manual_seed(R.SEED); np.random.seed(R.SEED)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

emb = R.maybe_apply_pca(R.load_embeddings(R.EMBEDDING_FILE), R.PCA_DIM, R.SEED)
frame = pd.read_parquet(R.TRAIN_FILE)
pairs = R.TransitionPairs(frame)
p = pairs.pairs.numpy()
src, tgt = p[:, 0], p[:, 1]
census = {
    'train_rows': int(len(frame)),
    'pairs': int(len(p)),
    'rows_without_history': int(len(frame) - len(p)),
    'source_equals_target': int((src == tgt).sum()),
    'distinct_sources': int(len(np.unique(src))),
    'distinct_targets': int(len(np.unique(tgt))),
    'distinct_pairs': int(len(np.unique(p, axis=0))),
}

config = R._tokenizer_config()
model = RQVAE(config, in_dim=emb.shape[1]).to(device)
if R.XAVIER_INIT:
    R.initialize_tiger_weights(model)
raw = model

rng = np.random.default_rng(R.SEED)
pick = rng.choice(len(p), size=R.PAIR_BATCH_SIZE_PER_RANK, replace=False)
source_ids = torch.from_numpy(src[pick]).to(device)
target_ids = torch.from_numpy(tgt[pick]).to(device)
all_emb = torch.from_numpy(emb)
pair_batch = all_emb[torch.cat((source_ids, target_ids)).cpu()].to(device)

def loss_and_grads(geometry_off):
    GEOM.GEOMETRY_OFF = geometry_off
    model.zero_grad(set_to_none=True)
    residuals = R._residuals_with_trace(raw, pair_batch)
    loss = R.behavior_contrastive_loss(residuals, source_ids, target_ids)
    loss.backward()
    enc = torch.cat([q.grad.reshape(-1) for q in raw.encoder.parameters() if q.grad is not None])
    cbs = [float(torch.linalg.vector_norm(l.embed.weight.grad)) if l.embed.weight.grad is not None else None
           for l in raw.rq.vq_layers]
    enc_norm = float(torch.linalg.vector_norm(enc))
    total = float(torch.linalg.vector_norm(torch.cat([q.grad.reshape(-1) for q in model.parameters() if q.grad is not None])))
    return float(loss), enc_norm, cbs, total

loss_on, enc_on, cb_on, total_on = loss_and_grads(False)
loss_off, enc_off, cb_off, total_off = loss_and_grads(True)
GEOM.GEOMETRY_OFF = False

# one real step: the frozen training composition (behaviour weight at its maximum) vs the recon-only
def one_step(weight):
    torch.manual_seed(R.SEED)
    m = RQVAE(config, in_dim=emb.shape[1]).to(device)
    if R.XAVIER_INIT:
        R.initialize_tiger_weights(m)
    opt = torch.optim.AdamW(m.parameters(), lr=R.LR, weight_decay=R.WEIGHT_DECAY)
    item_batch = all_emb[torch.from_numpy(np.sort(rng2.choice(len(emb), size=4096, replace=False)))].to(device)
    m.zero_grad(set_to_none=True)
    reconstructed, quant_loss, _, _ = m(item_batch)
    loss, _ = m.compute_loss(item_batch, reconstructed, quant_loss)
    if weight > 0:
        res = R._residuals_with_trace(m, pair_batch)
        bl = R.behavior_contrastive_loss(res, source_ids, target_ids)
        loss = loss + weight * bl
    loss.backward()
    before = {n: q.detach().clone() for n, q in m.named_parameters() if n.startswith('encoder.')}
    torch.nn.utils.clip_grad_norm_(m.parameters(), R.GRADIENT_CLIP_NORM)
    opt.step()
    delta = sum(float((q - before[n]).pow(2).sum()) for n, q in m.named_parameters() if n in before)
    norm = sum(float(q.pow(2).sum()) for q in before.values())
    return float(loss.detach()), delta, norm

rng2 = np.random.default_rng(R.SEED)
loss_recon_only, delta_recon, norm_enc = one_step(0.0)
rng2 = np.random.default_rng(R.SEED)
loss_with_beh, delta_with_beh, _ = one_step(R.BEHAVIOR_WEIGHT_MAX)

out = {
    'schema': 'genrec.issue290.verify_original/1',
    'device': str(device),
    'sampling_census': census,
    'pair_batch': int(len(pick)),
    'loss_geometry_on': loss_on, 'loss_geometry_off_euclidean': loss_off,
    'loss_changes_with_geometry': bool(abs(loss_on - loss_off) > 0.0),
    'grad_norm_encoder_geometry_on': enc_on, 'grad_norm_encoder_geometry_off': enc_off,
    'grad_norm_codebooks_geometry_on': cb_on, 'grad_norm_codebooks_geometry_off': cb_off,
    'grad_norm_total_geometry_on': total_on,
    'behavior_updates_encoder': bool(enc_on > 0.0),
    'behavior_updates_codebooks': [None if x is None else bool(x > 0.0) for x in cb_on],
    'codebook_grads_none_mean_no_gradient': [None if x is not None else True for x in cb_on],
    'step_recon_only_encoder_delta': delta_recon,
    'step_with_behavior_encoder_delta': delta_with_beh,
    'encoder_param_energy': norm_enc,
    'behavior_weight_used': R.BEHAVIOR_WEIGHT_MAX,
}
OUT.write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
