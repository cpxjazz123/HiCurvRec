from pathlib import Path
p = Path('train_rqvae.py'); s = p.read_text()

# --- constants: the L2 budget next to the R02 pair
s = s.replace("""PAIR_BUDGET_CODEBOOK = 0.10
PAIR_BUDGET_ENCODER  = 0.02""",
"""PAIR_BUDGET_CODEBOOK = 0.10
PAIR_BUDGET_CODEBOOK_L2 = 0.10   # Issue #289 R03: the same derivable 10 % rule at the second level
PAIR_BUDGET_ENCODER  = 0.02""")

# --- the pair terms: L1 + L2 codewords, the same pairs/margin, two hinges
s = s.replace("""def _pair_terms(raw_module, catalogue, index, rng, groups, beta_c=1.0, beta_e=1.0):
    \"\"\"One step's pair-ranking term: the frozen pairs' L1 codewords and their hinge loss.

    The pair items' codes are selected with the same assignment the training forward uses
    (the Sinkhorn path in training mode); the selection is an argmin, so the codes are constants
    with respect to the encoder and the loss reaches the **L1 codebook only**.
    \"\"\"
""",
"""def _pair_terms(raw_module, catalogue, index, rng, groups, beta_c=1.0, beta_c2=1.0, beta_e=1.0):
    \"\"\"One step's pair-ranking term: the frozen pairs' L1 **and L2** codewords.

    Issue #289 R03: both the first and the second selected codewords carry the same hinge on the
    same pairs and margin; each codebook has its own calibrated budget and the encoder receives
    the scaled straight-through path from both hinges.  The forward values are the real hard
    codewords at every level.
    \"\"\"
""")
s = s.replace("""    # Issue #289 R01: the real hard selected L1 codeword, with the per-module scaled backward.
    c1 = hard_level_embedding(tokens, raw_module.rq.vq_layers, LEVEL)
    z = raw_module.encoder(catalogue[items])
    q = scaled_ste_q(c1, z, beta_c, beta_e)
    return pair_ranking_loss(q, *rows, PAIR_MARGIN), q, rows""",
"""    # Issue #289 R01/R03: the real hard selected codewords, with the per-module scaled backward.
    c1 = hard_level_embedding(tokens, raw_module.rq.vq_layers, LEVEL)
    c2 = hard_level_embedding(tokens, raw_module.rq.vq_layers, LEVEL + 1)
    z = raw_module.encoder(catalogue[items])
    q1 = scaled_ste_q(c1, z, beta_c, beta_e)
    q2 = scaled_ste_q(c2, z, beta_c2, beta_e)
    loss = (pair_ranking_loss(q1, *rows, PAIR_MARGIN)
            + pair_ranking_loss(q2, *rows, PAIR_MARGIN))
    return loss, q1, rows""")

# --- the calibration: three modules (L1 cb, L2 cb, encoder)
s = s.replace("""def _calibrate_module_scales(raw_module, loader, catalogue, index, device, *,
                            codebook_budget=PAIR_BUDGET_CODEBOOK,
                            encoder_budget=PAIR_BUDGET_ENCODER, batches=8):""",
"""def _calibrate_module_scales(raw_module, loader, catalogue, index, device, *,
                            codebook_budget=PAIR_BUDGET_CODEBOOK,
                            codebook2_budget=PAIR_BUDGET_CODEBOOK_L2,
                            encoder_budget=PAIR_BUDGET_ENCODER, batches=8):""")
s = s.replace("""    rng = np.random.default_rng(SEED)
    codebook = raw_module.rq.vq_layers[LEVEL].embed.weight
    encoder_params = tuple(raw_module.encoder.parameters())
    cb_ratios, enc_ratios, cosines, enc_cosines = [], [], [], []
    pair_cb, recon_cb, pair_enc, recon_enc = [], [], [], []""",
"""    rng = np.random.default_rng(SEED)
    codebook = raw_module.rq.vq_layers[LEVEL].embed.weight
    codebook2 = raw_module.rq.vq_layers[LEVEL + 1].embed.weight
    encoder_params = tuple(raw_module.encoder.parameters())
    cb_ratios, cb2_ratios, enc_ratios, cosines, enc_cosines = [], [], [], [], []
    pair_cb, recon_cb, pair_cb2, recon_cb2, pair_enc, recon_enc = [], [], [], [], [], []""")
s = s.replace("""        g_cb = torch.autograd.grad(original, [codebook], retain_graph=True, allow_unused=True)[0]
        g_cb = torch.zeros_like(codebook) if g_cb is None else g_cb""",
"""        g_cb = torch.autograd.grad(original, [codebook], retain_graph=True, allow_unused=True)[0]
        g_cb = torch.zeros_like(codebook) if g_cb is None else g_cb
        g_cb2 = torch.autograd.grad(original, [codebook2], retain_graph=True, allow_unused=True)[0]
        g_cb2 = torch.zeros_like(codebook2) if g_cb2 is None else g_cb2""")
s = s.replace("""        p_cb = torch.autograd.grad(pair_loss, [codebook], retain_graph=True, allow_unused=True)[0]
        p_cb = torch.zeros_like(codebook) if p_cb is None else p_cb""",
"""        p_cb = torch.autograd.grad(pair_loss, [codebook], retain_graph=True, allow_unused=True)[0]
        p_cb = torch.zeros_like(codebook) if p_cb is None else p_cb
        p_cb2 = torch.autograd.grad(pair_loss, [codebook2], retain_graph=True, allow_unused=True)[0]
        p_cb2 = torch.zeros_like(codebook2) if p_cb2 is None else p_cb2""")
s = s.replace("""        cb_n = float(torch.linalg.vector_norm(g_cb))
        pc_n = float(torch.linalg.vector_norm(p_cb))""",
"""        cb_n = float(torch.linalg.vector_norm(g_cb))
        pc_n = float(torch.linalg.vector_norm(p_cb))
        cb2_n = float(torch.linalg.vector_norm(g_cb2))
        pc2_n = float(torch.linalg.vector_norm(p_cb2))""")
s = s.replace("""        if cb_n > 0.0 and pc_n > 0.0:
            cb_ratios.append(cb_n / pc_n)
            cosines.append(float((g_cb.double() * p_cb.double()).sum() / (cb_n * pc_n)))""",
"""        if cb_n > 0.0 and pc_n > 0.0:
            cb_ratios.append(cb_n / pc_n)
            cosines.append(float((g_cb.double() * p_cb.double()).sum() / (cb_n * pc_n)))
        if cb2_n > 0.0 and pc2_n > 0.0:
            cb2_ratios.append(cb2_n / pc2_n)""")
s = s.replace("""        pair_cb.append(pc_n); recon_cb.append(cb_n)
        pair_enc.append(penc_n); recon_enc.append(enc_n)""",
"""        pair_cb.append(pc_n); recon_cb.append(cb_n)
        pair_cb2.append(pc2_n); recon_cb2.append(cb2_n)
        pair_enc.append(penc_n); recon_enc.append(enc_n)""")
s = s.replace("""    if not cb_ratios or not enc_ratios:
        raise RuntimeError('the pair-ranking calibration produced no measurable gradient')
    beta_c = float(codebook_budget * min(cb_ratios))
    beta_e = float(encoder_budget * min(enc_ratios))
    if not (np.isfinite(beta_c) and beta_c > 0.0 and np.isfinite(beta_e) and beta_e > 0.0):
        raise RuntimeError('the calibrated module scales are not representable as positive floats')""",
"""    if not cb_ratios or not cb2_ratios or not enc_ratios:
        raise RuntimeError('the pair-ranking calibration produced no measurable gradient')
    beta_c = float(codebook_budget * min(cb_ratios))
    beta_c2 = float(codebook2_budget * min(cb2_ratios))
    beta_e = float(encoder_budget * min(enc_ratios))
    if not (np.isfinite(beta_c) and beta_c > 0.0 and np.isfinite(beta_c2) and beta_c2 > 0.0
            and np.isfinite(beta_e) and beta_e > 0.0):
        raise RuntimeError('the calibrated module scales are not representable as positive floats')""")
s = s.replace("""        'beta_c': beta_c, 'beta_e': beta_e, 'lambda': 1.0,
        'codebook_budget': float(codebook_budget), 'encoder_budget': float(encoder_budget),""",
"""        'beta_c': beta_c, 'beta_c2': beta_c2, 'beta_e': beta_e, 'lambda': 1.0,
        'codebook_budget': float(codebook_budget), 'codebook2_budget': float(codebook2_budget),
        'encoder_budget': float(encoder_budget),
        'binding_ratio_codebook_l2': float(min(cb2_ratios)),
        'median_ratio_codebook_l2': float(np.median(cb2_ratios)),
        'pair_grad_norm_codebook_l2': round(float(np.mean(pair_cb2)), 8),
        'recon_grad_norm_codebook_l2': round(float(np.mean(recon_cb2)), 8),
        'weighted_pair_grad_norm_codebook_l2': round(float(np.mean(pair_cb2)) * beta_c2, 10),""")

# --- the dispatch site: three scales, the DDP min over all three
s = s.replace("""    pair_calibration = _calibrate_module_scales(
        raw_module, loader, pair_catalogue, pair_index, device)
    beta_c = float(pair_calibration['beta_c'])
    beta_e = float(pair_calibration['beta_e'])
    if world_size > 1:
        # the codebooks and the encoder are shared across the ranks, so the scales must agree
        holder = torch.tensor([beta_c, beta_e], device=device)
        dist.all_reduce(holder, op=dist.ReduceOp.MIN)
        beta_c, beta_e = float(holder[0].item()), float(holder[1].item())
    pair_calibration['beta_c'] = beta_c
    pair_calibration['beta_e'] = beta_e""",
"""    pair_calibration = _calibrate_module_scales(
        raw_module, loader, pair_catalogue, pair_index, device)
    beta_c = float(pair_calibration['beta_c'])
    beta_c2 = float(pair_calibration['beta_c2'])
    beta_e = float(pair_calibration['beta_e'])
    if world_size > 1:
        # the codebooks and the encoder are shared across the ranks, so the scales must agree
        holder = torch.tensor([beta_c, beta_c2, beta_e], device=device)
        dist.all_reduce(holder, op=dist.ReduceOp.MIN)
        beta_c, beta_c2, beta_e = (float(holder[0].item()), float(holder[1].item()),
                                   float(holder[2].item()))
    pair_calibration['beta_c'] = beta_c
    pair_calibration['beta_c2'] = beta_c2
    pair_calibration['beta_e'] = beta_e""")
s = s.replace("""        print(f"[RQ-VAE] behavioural scales beta_c={beta_c:.6e} beta_e={beta_e:.6e} \"""",
"""        print(f"[RQ-VAE] behavioural scales beta_c={beta_c:.6e} beta_c2={beta_c2:.6e} beta_e={beta_e:.6e} \"""")
s = s.replace("""            pair_loss, pair_q, pair_rows = _pair_terms(
                raw_module, pair_catalogue, pair_index, pair_rng, PAIR_GROUPS, beta_c, beta_e)""",
"""            pair_loss, pair_q, pair_rows = _pair_terms(
                raw_module, pair_catalogue, pair_index, pair_rng, PAIR_GROUPS, beta_c, beta_c2, beta_e)""")
p.write_text(s)
print('patched')
