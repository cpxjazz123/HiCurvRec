from pathlib import Path
p = Path('stage2_RQ-VAE/TIGER_l1_encb_rq/pair_rank_loss.py')
s = p.read_text()
s = s.replace("""def pair_distances(q: torch.Tensor, pos_b, pos_c, neg_d, neg_e):""",
"""def scaled_ste_q(c1: torch.Tensor, z: torch.Tensor, beta_c: float, beta_e: float) -> torch.Tensor:
    \"\"\"Issue #289 R01: the per-module scaled straight-through behavioural path.

    The forward value is bit-identical to the **real hard selected L1 codeword** ``c1``; the backward
    routes ``beta_c`` to the codeword embedding and ``beta_e`` to the encoder output ``z``, so the
    same distance-ranking loss updates both modules with their *own* budget (the #287 R3's single
    lambda bound the tiny L1 reconstruction gradient and starved the encoder to 0.0185 % of its own).
    \"\"\"
    if not (beta_c > 0.0 and beta_e > 0.0):
        raise ValueError("both behavioural scales must be positive")
    if c1.shape != z.shape:
        raise ValueError("c1 and z must share the shape")
    return c1.detach() + float(beta_c) * (c1 - c1.detach()) + float(beta_e) * (z - z.detach())


def pair_distances(q: torch.Tensor, pos_b, pos_c, neg_d, neg_e):""")
p.write_text(s)
t = Path('stage2_RQ-VAE/TIGER_l1_encb_rq/train_rqvae.py')
u = t.read_text()
u = u.replace('ARM_NAME = "TIGER_l1_pairrank_rq"', 'ARM_NAME = "TIGER_l1_encb_rq"')
u = u.replace("""from pair_rank_loss import (LEVEL, PairIndex, hard_level_embedding, pair_ranking_diagnostics,
                            pair_ranking_loss)""",
"""from pair_rank_loss import (LEVEL, PairIndex, hard_level_embedding, pair_ranking_diagnostics,
                            pair_ranking_loss, scaled_ste_q)""")
u = u.replace("""    q = hard_level_embedding(tokens, raw_module.rq.vq_layers, LEVEL)
    return pair_ranking_loss(q, *rows, PAIR_MARGIN), q, rows""",
"""    # Issue #289 R01: the real hard selected L1 codeword, with the per-module scaled backward.
    c1 = hard_level_embedding(tokens, raw_module.rq.vq_layers, LEVEL)
    z = raw_module.encoder(catalogue[items])
    q = scaled_ste_q(c1, z, beta_c, beta_e)
    return pair_ranking_loss(q, *rows, PAIR_MARGIN), q, rows""")
u = u.replace("""def _pair_terms(raw_module, catalogue, index, rng, groups):""",
"""def _pair_terms(raw_module, catalogue, index, rng, groups, beta_c=1.0, beta_e=1.0):""")
t.write_text(u)
print('ok')
