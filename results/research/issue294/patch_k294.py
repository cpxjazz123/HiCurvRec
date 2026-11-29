"""Issue #294: patch the candidate tree with the L1 soft-assignment consistency auxiliary loss.

Copy source: stage2_RQ-VAE/baseline/TIGER_2018_beh_rq.
The auxiliary term (frozen constants from CALIBRATION_294.json, tables from aux_percentiles.npz):
Jensen-Shannon divergence between the two pair endpoints' L1 soft assignments (softmax over the
existing L1 squared distances at the frozen temperature, codebook detached), penalised only above
the per-pair bound prescribed by the selected percentile signal (higher percentile = stricter
bound), missing percentiles excluded. Only the encoder receives gradients from this term.
Three copies differ only by AUX_SIGNAL: curvature | cooc | shuffled.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
OUT = Path(__file__).resolve().parent

CONSTANTS = '''# Issue #294: the L1 soft-assignment consistency auxiliary loss. The temperature, the tolerance
# range and the coefficient are frozen in CALIBRATION_294.json (training distribution only).
AUX_CALIBRATION = REPO_ROOT / "results" / "research" / "issue294" / "CALIBRATION_294.json"
AUX_TABLE = REPO_ROOT / "results" / "research" / "issue294" / "aux_percentiles.npz"
AUX_SIGNAL = "%SIGNAL%"      # curvature | cooc | shuffled
AUX_N_ITEMS = 9922
'''

AUX_BLOCK = '''

def _aux_setup():
    import json as _json
    calibration = _json.loads(AUX_CALIBRATION.read_text())
    table = np.load(AUX_TABLE)
    order = np.argsort(table["key"], kind="stable")
    keys = torch.from_numpy(table["key"][order].astype(np.int64))
    column = {"curvature": "p_curv", "cooc": "p_cooc", "shuffled": "p_shuffled"}[AUX_SIGNAL]
    values = torch.from_numpy(table[column][order].astype(np.float32))
    return calibration, keys, values


def aux_pair_percentile(source_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """The frozen percentile of each pair under the configured signal (NaN = excluded)."""
    lo = torch.minimum(source_ids, target_ids).to(torch.int64)
    hi = torch.maximum(source_ids, target_ids).to(torch.int64)
    keys = lo * AUX_N_ITEMS + hi
    position = torch.searchsorted(_AUX_KEY, keys.cpu()).clamp(max=len(_AUX_KEY) - 1)
    found = _AUX_KEY[position] == keys.cpu()
    values = torch.where(found, _AUX_VALUE[position],
                         torch.full_like(_AUX_VALUE[position], float("nan")))
    return values.to(source_ids.device)


def aux_l1_consistency(residuals: torch.Tensor, source_ids: torch.Tensor,
                       target_ids: torch.Tensor, codebook1: torch.Tensor) -> torch.Tensor:
    """The one-sided JS penalty over the pairs with a defined percentile."""
    batch = int(source_ids.shape[0])
    latent = residuals[0]
    source, target = latent[:batch], latent[batch:]
    code = codebook1.detach()
    d_s = source.pow(2).sum(1, keepdim=True) - 2 * source @ code.t() + code.pow(2).sum(1, keepdim=True).t()
    d_t = target.pow(2).sum(1, keepdim=True) - 2 * target @ code.t() + code.pow(2).sum(1, keepdim=True).t()
    temperature = float(_AUX_CAL["temperature"])
    p_s = torch.softmax(-d_s / temperature, dim=1)
    p_t = torch.softmax(-d_t / temperature, dim=1)
    midpoint = 0.5 * (p_s + p_t)
    log_mid = midpoint.clamp_min(1e-12).log()
    js = 0.5 * ((p_s * (p_s.clamp_min(1e-12).log() - log_mid)).sum(1)
                + (p_t * (p_t.clamp_min(1e-12).log() - log_mid)).sum(1))
    percentile = aux_pair_percentile(source_ids, target_ids)
    defined = torch.isfinite(percentile)
    valid = source_ids.ne(target_ids) & defined
    if not bool(valid.any()):
        return residuals.sum() * 0.0
    bound = float(_AUX_CAL["bound_hi"]) - (float(_AUX_CAL["bound_hi"]) - float(_AUX_CAL["bound_lo"])) * percentile
    excess = torch.relu(js - bound)
    return excess[valid].mean()
'''

AUX_INIT = '''
_AUX_CAL, _AUX_KEY, _AUX_VALUE = _aux_setup()
_AUX_LAMBDA = float(_AUX_CAL["lambda"])
'''


def patch(signal: str, arm: str, variant: str) -> Path:
    target = REPO / "stage2_RQ-VAE" / arm
    import shutil
    if target.exists():
        shutil.rmtree(target)
    import subprocess
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "logs",
                    str(BASE) + "/", str(target) + "/"], check=True)
    path = target / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_2018_beh_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_beh_rq"', f'ARM_NAME = "{arm}"', 1)
    text = text.replace('ARM_VARIANT = "R48C0A"', f'ARM_VARIANT = "{variant}"', 1)
    anchor = "GRADIENT_CLIP_NORM  = 1.0"
    assert anchor in text
    text = text.replace(anchor, CONSTANTS.replace("%SIGNAL%", signal) + "\n" + anchor, 1)
    marker = "\n\ndef _tokenizer_config() -> SimpleNamespace:"
    assert marker in text
    text = text.replace(marker, AUX_BLOCK + AUX_INIT + marker, 1)
    old_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )"""
    new_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )
            behavior_loss = behavior_loss + _AUX_LAMBDA * aux_l1_consistency(
                residuals, source_ids, target_ids,
                raw_module.rq.vq_layers[0].get_code_embs())"""
    assert old_call in text
    text = text.replace(old_call, new_call, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))
    return target


if __name__ == "__main__":
    patch("curvature", "TIGER_2018_auxc_rq", "AUXCURV")
    patch("cooc", "TIGER_2018_auxk_rq", "AUXCOOC")
    patch("shuffled", "TIGER_2018_auxx_rq", "AUXSHUF")
