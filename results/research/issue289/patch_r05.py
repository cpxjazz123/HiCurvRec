from pathlib import Path
t = Path('train_rqvae.py'); s = t.read_text()
s = s.replace('ARM_NAME = "TIGER_l1_enc_bw_rq"', 'ARM_NAME = "TIGER_l1_enc_sa_rq"')
s = s.replace('PAIR_INDEX_FILE   = REPO_ROOT / "results" / "research" / "issue274" / "pairs_index.npz"',
              'PAIR_INDEX_FILE   = REPO_ROOT / "results" / "research" / "issue287" / "pairs_same_anchor.npz"')
s = s.replace("PAIR_MARGIN        = 0.2", "PAIR_MARGIN        = 0.00643804669380188  # the same-anchor index's frozen L1-scale margin")
# the same-anchor index: the pairs become the anchor-based contrast (anchor, pos) vs (anchor, neg)
s = s.replace("""    pair_index = PairIndex.load(PAIR_INDEX_FILE)""",
"""    # Issue #289 R05: the same-anchor index stores (anchor, pos, neg); the anchor is both the
    # positive pair's and the negative pair's first element, so the frozen pair form evaluates the
    # anchor-based contrast without any other change.
    _sa = np.load(PAIR_INDEX_FILE)
    pair_index = PairIndex(_sa['anchor'], _sa['anchor'], _sa['pos'],
                           _sa['anchor'], _sa['neg'],
                           _sa['pos_curvature'], _sa['neg_curvature'], _sa['is_holdout'])""")
# the bucket weight: the anchor's L1 population (the round-7 rule, the same derivation as R04)
s = s.replace("""        weight = 0.5 * (bucket[index.neg_d[selected]] + bucket[index.neg_e[selected]])""",
"""        # Issue #289 R05: the anchor's bucket population weights the separation (the round-7 rule;
        # with the same-anchor index both pairs start at the anchor).
        weight = bucket[index.pos_b[selected]]""")
t.write_text(s)
print('patched')
