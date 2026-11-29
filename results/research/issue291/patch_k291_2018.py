"""Issue #291 (2018 data): patch the candidate tree from the 2018 iteration baseline.

Copy source: stage2_RQ-VAE/baseline/TIGER_2018_beh_rq (Euclidean behaviour contrast, 1000 epochs).
The single mechanism change: every native positive's loss contribution is multiplied by the
pre-registered curvature weight from weights_2018.npz (BFS sectional proxy, cell percentile,
fallback 1, batch-mean-1 normalisation of the defined weights).
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WT = REPO / "stage2_RQ-VAE" / "TIGER_2018_kwt_rq"

WEIGHTS_CONSTANT = '''# Issue #291 (2018): the curvature weight table over the native positive pairs
# (results/research/issue291/build_weights_2018.py). NaN = no defined section -> weight 1.
CURVATURE_WEIGHTS = REPO_ROOT / "results" / "research" / "issue291" / "weights_2018.npz"
WEIGHTS_N_ITEMS = 9922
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
    keys = lo * WEIGHTS_N_ITEMS + hi
    position = torch.searchsorted(_PAIR_WEIGHT_KEY, keys.cpu())
    position = position.clamp(max=len(_PAIR_WEIGHT_KEY) - 1)
    found = _PAIR_WEIGHT_KEY[position] == keys.cpu()
    weights = torch.where(found, _PAIR_WEIGHT_VALUE[position],
                          torch.full_like(_PAIR_WEIGHT_VALUE[position], float("nan")))
    return weights.to(source_ids.device)
'''


def patch() -> None:
    path = WT / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_2018_beh_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_beh_rq"', 'ARM_NAME = "TIGER_2018_kwt_rq"', 1)
    text = text.replace('ARM_VARIANT = "R48C0A"', 'ARM_VARIANT = "KWT2018"', 1)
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
            losses.append(F.cross_entropy(logits[valid], labels[valid]))
    if not losses:"""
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
            losses.append(terms.mean())
    if not losses:"""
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

    marker = "\n\ndef _tokenizer_config() -> SimpleNamespace:"
    assert marker in text
    text = text.replace(marker, WEIGHTS_LOOKUP + marker, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch()
