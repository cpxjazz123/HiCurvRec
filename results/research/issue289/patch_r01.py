from pathlib import Path
import re
t = Path('stage2_RQ-VAE/TIGER_l1_encb_rq/train_rqvae.py')
u = t.read_text()

NEW_FUNC = '''def _calibrate_module_scales(raw_module, loader, catalogue, index, device, *,
                            budget=PAIR_BUDGET, batches=8):
    """Issue #289 R01: the per-module behavioural gradient scales.

    ``q = stopgrad(c1) + beta_c (c1 - stopgrad(c1)) + beta_e (z - stopgrad(z))`` — the forward is the
    real hard L1 codeword and the backward routes ``beta_c`` to the L1 codebook and ``beta_e`` to the
    encoder.  Each scale is set so the weighted pair gradient is ``budget`` of that module's **own**
    reconstruction gradient.  The #287 R3 audit: one shared lambda bound the L1 codebook (its recon
    gradient 9.72e-06 is the smallest) and left the encoder at 0.0185 % of its own recon gradient.
    """
    rng = np.random.default_rng(SEED)
    codebook = raw_module.rq.vq_layers[LEVEL].embed.weight
    encoder_params = tuple(raw_module.encoder.parameters())
    cb_ratios, enc_ratios, cosines, enc_cosines = [], [], [], []
    pair_cb, recon_cb, pair_enc, recon_enc = [], [], [], []
    for batch_index, (batch,) in enumerate(loader):
        if batch_index >= batches:
            break
        batch = batch.to(device, non_blocking=True)
        reconstructed, quant_parts, _, _ = raw_module(batch)
        original, _components = CRITERION(reconstructed, batch, quant_parts)
        g_cb = torch.autograd.grad(original, [codebook], retain_graph=True, allow_unused=True)[0]
        g_cb = torch.zeros_like(codebook) if g_cb is None else g_cb
        g_enc = torch.autograd.grad(original, encoder_params, retain_graph=True, allow_unused=True)
        g_enc = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(encoder_params, g_enc))
        pair_loss, _q, _rows = _pair_terms(raw_module, catalogue, index, rng, PAIR_GROUPS)
        if pair_loss is None:
            continue
        p_cb = torch.autograd.grad(pair_loss, [codebook], retain_graph=True, allow_unused=True)[0]
        p_cb = torch.zeros_like(codebook) if p_cb is None else p_cb
        p_enc = torch.autograd.grad(pair_loss, encoder_params, retain_graph=False, allow_unused=True)
        p_enc = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(encoder_params, p_enc))
        cb_n = float(torch.linalg.vector_norm(g_cb))
        pc_n = float(torch.linalg.vector_norm(p_cb))
        enc_n = float(torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in g_enc])))
        penc_n = float(torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in p_enc])))
        if cb_n > 0.0 and pc_n > 0.0:
            cb_ratios.append(cb_n / pc_n)
            cosines.append(float((g_cb.double() * p_cb.double()).sum() / (cb_n * pc_n)))
        if enc_n > 0.0 and penc_n > 0.0:
            enc_ratios.append(enc_n / penc_n)
            gcat = torch.cat([g.reshape(-1) for g in g_enc]).double()
            pcat = torch.cat([g.reshape(-1) for g in p_enc]).double()
            enc_cosines.append(float((gcat * pcat).sum() / (enc_n * penc_n)))
        pair_cb.append(pc_n); recon_cb.append(cb_n)
        pair_enc.append(penc_n); recon_enc.append(enc_n)
    if not cb_ratios or not enc_ratios:
        raise RuntimeError('the pair-ranking calibration produced no measurable gradient')
    beta_c = float(budget * min(cb_ratios))
    beta_e = float(budget * min(enc_ratios))
    if not (np.isfinite(beta_c) and beta_c > 0.0 and np.isfinite(beta_e) and beta_e > 0.0):
        raise RuntimeError('the calibrated module scales are not representable as positive floats')
    return {
        'beta_c': beta_c, 'beta_e': beta_e, 'lambda': 1.0, 'budget': float(budget),
        'binding_ratio_codebook': float(min(cb_ratios)),
        'binding_ratio_encoder': float(min(enc_ratios)),
        'median_ratio_codebook': float(np.median(cb_ratios)),
        'median_ratio_encoder': float(np.median(enc_ratios)),
        'reconstruction_cosine_codebook': float(np.mean(cosines)) if cosines else None,
        'reconstruction_cosine_encoder': float(np.mean(enc_cosines)) if enc_cosines else None,
        'pair_grad_norm_codebook': round(float(np.mean(pair_cb)), 8),
        'recon_grad_norm_codebook': round(float(np.mean(recon_cb)), 8),
        'pair_grad_norm_encoder': round(float(np.mean(pair_enc)), 8),
        'recon_grad_norm_encoder': round(float(np.mean(recon_enc)), 8),
        'weighted_pair_grad_norm_codebook': round(float(np.mean(pair_cb)) * beta_c, 10),
        'weighted_pair_grad_norm_encoder': round(float(np.mean(pair_enc)) * beta_e, 10),
        'margin': PAIR_MARGIN, 'supervised_level': int(LEVEL),
        'groups_per_step': PAIR_GROUPS, 'ramp_steps': PAIR_RAMP_STEPS,
        'measured_batches': len(cb_ratios),
    }


'''
start = u.index('def _calibrate_pair_weight(')
end = u.index('def main() -> None:')
u = u[:start] + NEW_FUNC + u[end:]

CALL_OLD = '''    pair_weight, pair_calibration = _calibrate_pair_weight(
        raw_module, loader, pair_catalogue, pair_index, device)
    if world_size > 1:
        # the codebooks are shared across the ranks, so the weight must be identical on every rank
        holder = torch.tensor([pair_weight], device=device)
        dist.all_reduce(holder, op=dist.ReduceOp.MIN)
        pair_weight = float(holder.item())
    pair_calibration['lambda'] = pair_weight
    if rank == 0:
        _record(rank, "pair_calibration", **pair_calibration)
        print(f"[RQ-VAE] pair-ranking weight={pair_weight:.6e} margin={PAIR_MARGIN:.6f} "
              f"groups={PAIR_GROUPS} ramp={PAIR_RAMP_STEPS}", flush=True)'''
CALL_NEW = '''    pair_calibration = _calibrate_module_scales(
        raw_module, loader, pair_catalogue, pair_index, device)
    beta_c = float(pair_calibration['beta_c'])
    beta_e = float(pair_calibration['beta_e'])
    if world_size > 1:
        # the codebooks and the encoder are shared across the ranks, so the scales must agree
        holder = torch.tensor([beta_c, beta_e], device=device)
        dist.all_reduce(holder, op=dist.ReduceOp.MIN)
        beta_c, beta_e = float(holder[0].item()), float(holder[1].item())
    pair_calibration['beta_c'] = beta_c
    pair_calibration['beta_e'] = beta_e
    pair_weight = 1.0
    if rank == 0:
        _record(rank, "pair_calibration", **pair_calibration)
        print(f"[RQ-VAE] behavioural scales beta_c={beta_c:.6e} beta_e={beta_e:.6e} "
              f"margin={PAIR_MARGIN:.6f} groups={PAIR_GROUPS} ramp={PAIR_RAMP_STEPS}", flush=True)'''
assert CALL_OLD in u
u = u.replace(CALL_OLD, CALL_NEW, 1)

u = u.replace('''            pair_loss, pair_q, pair_rows = _pair_terms(
                raw_module, pair_catalogue, pair_index, pair_rng, PAIR_GROUPS)''',
'''            pair_loss, pair_q, pair_rows = _pair_terms(
                raw_module, pair_catalogue, pair_index, pair_rng, PAIR_GROUPS, beta_c, beta_e)''', 1)
u = u.replace('''                loss = loss + pair_weight * pair_scale * pair_loss''',
'''                loss = loss + pair_scale * pair_loss''', 1)
t.write_text(u)
print('patched')
