"""Issue #291: build the paired control and candidate trees from the archived r48c10 recipe.

control (TIGER_k291_ctl_rq): the r48k2 behaviour loss with every native positive weight 1 —
  the #290 accumulated-gradient single-card transcription of the four-rank protocol, the
  curvature-guided replacement switched off (ratio 0.0).
candidate (TIGER_k291_wt_rq): the same tree plus the pre-registered curvature weight
  multiplication on the positive terms of ``behavior_contrastive_loss``.

Run once from the repo root; the scripts are kept as the experiment's provenance.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CTL = REPO / "stage2_RQ-VAE" / "TIGER_k291_ctl_rq"
WT = REPO / "stage2_RQ-VAE" / "TIGER_k291_wt_rq"

ACCUM_OLD_STEPS = """    total_steps = max(1, EPOCHS * len(loader))
    warmup_steps = max(0, WARMUP_EPOCHS * len(loader))"""
ACCUM_NEW_STEPS = """    # Issue #290/#291: the single-card transcription of the four-rank protocol — one optimizer
    # step per epoch over the accumulated per-rank batches (the gradient of the four-rank mean),
    # and one pair batch per epoch (the historical per-rank contrastive pool).
    total_steps = max(1, EPOCHS)
    warmup_steps = max(0, WARMUP_EPOCHS)"""


def patch_control() -> None:
    path = CTL / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_r48c10_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_r48c10_rq"', 'ARM_NAME = "TIGER_k291_ctl_rq"', 1)
    text = text.replace('ARM_VARIANT = "R48C10"', 'ARM_VARIANT = "K291CTL"', 1)
    assert "POSITIVE_CURVATURE_RATIO = 0.1" in text
    text = text.replace("POSITIVE_CURVATURE_RATIO = 0.1", "POSITIVE_CURVATURE_RATIO = 0.0", 1)
    text = text.replace(
        "BATCH_SIZE_PER_RANK = 16384      # Issue #290: the original r48k2 global batch (4 x 4096) with one visible GPU",
        "BATCH_SIZE_PER_RANK = 4096       # Issue #290: the historical per-rank batch; the four-rank gradient is accumulated",
        1,
    )
    assert ACCUM_OLD_STEPS in text
    text = text.replace(ACCUM_OLD_STEPS, ACCUM_NEW_STEPS, 1)
    old_loop = """        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, quant_loss, _, _ = model(batch)
            # === DDP 包装下, 通过 .module 调 compute_loss (避免 DDP all_reduce 干扰) ===
            loss, recon_loss = raw_module.compute_loss(batch, reconstructed, quant_loss)
            behavior_loss = torch.zeros((), device=device)
            if epoch_weight > 0.0:
                pairs = next(pair_cycle).to(device, non_blocking=True)
                source_ids, target_ids = pairs[:, 0], pairs[:, 1]
                pair_batch = all_embeddings[
                    torch.cat((source_ids, target_ids)).cpu()
                ].to(device, non_blocking=True)
                residuals = _residuals_with_trace(raw_module, pair_batch)
                behavior_loss = behavior_contrastive_loss(
                    residuals, source_ids, target_ids
                )
                loss = loss + epoch_weight * behavior_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            loss.backward()
            if GRADIENT_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
            behaviors.append(float(behavior_loss.detach()))"""
    new_loop = """        optimizer.zero_grad(set_to_none=True)
        n_chunks = max(1, len(loader))
        behavior_loss = torch.zeros((), device=device)
        if epoch_weight > 0.0:
            # one pair batch per epoch: the historical per-rank contrastive pool
            pairs = next(pair_cycle).to(device, non_blocking=True)
            source_ids, target_ids = pairs[:, 0], pairs[:, 1]
            pair_batch = all_embeddings[
                torch.cat((source_ids, target_ids)).cpu()
            ].to(device, non_blocking=True)
            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            reconstructed, quant_loss, _, _ = model(batch)
            # === DDP 包装下, 通过 .module 调 compute_loss (避免 DDP all_reduce 干扰) ===
            loss, recon_loss = raw_module.compute_loss(batch, reconstructed, quant_loss)
            if not torch.isfinite(loss):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            # the four-rank mean = the mean of the per-rank batch means
            (loss / n_chunks).backward()
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
        if epoch_weight > 0.0:
            (epoch_weight * behavior_loss).backward()
        if GRADIENT_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        optimizer.step()
        scheduler.step()
        behaviors.append(float(behavior_loss.detach()))"""
    assert old_loop in text, "the r48k2 train loop drifted from the #290 transcription"
    text = text.replace(old_loop, new_loop, 1)
    path.write_text(text)
    print("control patched:", path.relative_to(REPO))


WEIGHTS_CONSTANT = '''# Issue #291: the pre-registered curvature weight table over the native positive pairs
# (results/research/issue291/build_weights.py). NaN = no defined section -> weight 1.
CURVATURE_WEIGHTS = REPO_ROOT / "results" / "research" / "issue291" / "weights_291.npz"
CURVATURE_WEIGHT_LO, CURVATURE_WEIGHT_HI = 0.75, 1.25
'''

WEIGHTS_LOOKUP = '''

def load_pair_weights(path: Path = CURVATURE_WEIGHTS) -> tuple[torch.Tensor, torch.Tensor]:
    table = np.load(path)
    order = np.argsort(table["key"], kind="stable")
    keys = torch.from_numpy(table["key"][order].astype(np.int64))
    values = torch.from_numpy(table["weight"][order].astype(np.float32))
    return keys, values


_PAIR_WEIGHT_KEY, _PAIR_WEIGHT_VALUE = load_pair_weights()


def pair_weights_for(source_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """The raw curvature weight of each positive pair (NaN when the section is undefined)."""
    lo = torch.minimum(source_ids, target_ids).to(torch.int64)
    hi = torch.maximum(source_ids, target_ids).to(torch.int64)
    keys = lo * 24587 + hi
    position = torch.searchsorted(_PAIR_WEIGHT_KEY, keys.cpu())
    position = position.clamp(max=len(_PAIR_WEIGHT_KEY) - 1)
    found = _PAIR_WEIGHT_KEY[position] == keys.cpu()
    weights = torch.where(found, _PAIR_WEIGHT_VALUE[position],
                          torch.full_like(_PAIR_WEIGHT_VALUE[position], float("nan")))
    return weights.to(source_ids.device)
'''


def patch_candidate() -> None:
    path = WT / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_k291_ctl_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_k291_ctl_rq"', 'ARM_NAME = "TIGER_k291_wt_rq"', 1)
    text = text.replace('ARM_VARIANT = "K291CTL"', 'ARM_VARIANT = "K291WT"', 1)
    anchor = "GRADIENT_CLIP_NORM  = 1.0"
    assert anchor in text
    text = text.replace(anchor, WEIGHTS_CONSTANT + "\n" + anchor, 1)

    old_signature = """def behavior_contrastive_loss(
    residuals: torch.Tensor,
    source_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:"""
    new_signature = """def behavior_contrastive_loss(
    residuals: torch.Tensor,
    source_ids: torch.Tensor,
    target_ids: torch.Tensor,
    pair_weights: torch.Tensor | None = None,
) -> torch.Tensor:"""
    assert old_signature in text
    text = text.replace(old_signature, new_signature, 1)

    old_tail = """        valid = source_ids.ne(target_ids)
        if bool(valid.any()):
            labels = torch.arange(batch_size, device=source_ids.device)
            losses.append(F.cross_entropy(logits[valid], labels[valid]))"""
    new_tail = """        valid = source_ids.ne(target_ids)
        if bool(valid.any()):
            labels = torch.arange(batch_size, device=source_ids.device)
            terms = F.cross_entropy(logits[valid], labels[valid], reduction="none")
            if pair_weights is not None:
                # Issue #291: keep the fallback pairs at weight 1, normalise the defined
                # weights to batch-mean 1 (over the valid non-fallback rows), then weight.
                weights = pair_weights.to(device=terms.device, dtype=terms.dtype)[valid]
                fallback = torch.isnan(weights)
                weights = torch.where(fallback, torch.ones_like(weights), weights)
                if bool((~fallback).any()):
                    scale = 1.0 / weights[~fallback].mean()
                    weights = torch.where(fallback, weights, weights * scale)
                terms = terms * weights
            losses.append(terms.mean())"""
    assert old_tail in text
    text = text.replace(old_tail, new_tail, 1)

    old_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )"""
    new_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids,
                pair_weights=pair_weights_for(source_ids, target_ids),
            )"""
    assert old_call in text
    text = text.replace(old_call, new_call, 1)

    # the lookup functions live after the loss definition, before the training entry
    marker = "\n\ndef main() -> None:"
    assert marker in text
    text = text.replace(marker, WEIGHTS_LOOKUP + marker, 1)
    path.write_text(text)
    print("candidate patched:", path.relative_to(REPO))


if __name__ == "__main__":
    patch_control()
    patch_candidate()
