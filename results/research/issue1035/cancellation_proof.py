"""Issue #1035: prove the CANP potential cancels under symmetric degree normalisation."""
import importlib, json, sys
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT = Path('.').resolve()
rows = []
for motif, mod in (('m3','graphm3'), ('wedge','graphwedge'), ('m4','graphm4'),
                   ('ffl','graphffl'), ('recip','graphrecip')):
    tree = ROOT/f'stage2_RQ-VAE/TIGER_2018_graph{motif}_geokernel_u1_canp_rq'
    sys.path.insert(0, str(tree))
    M = importlib.import_module(mod)
    C = importlib.import_module('canp')
    W = importlib.import_module('geokernel_u1_' + motif)
    cal, graph = W.load_calibration(), W.load_graph()
    A = graph.tocsr().astype(np.float64)
    p = C.potentials(cal['curvatures'],
                     C.curvature_score(cal['raw'], cal['curvatures'], cal['block_scales']),
                     cal['valid'])
    Aw = C.weighted_adjacency(A, p)
    r0, r1 = M.motif_matrix(A), M.motif_matrix(Aw)
    pick = (lambda r: r[1]) if len(r0) == 3 else (lambda r: r[3])
    g0, g1 = pick(r0), pick(r1)
    delta = float(abs(g1 - g0).max()) if g0.nnz and g1.nnz else 0.0
    a0, i0 = W.build_target()
    base = M.build_arrays(A, np.asarray(cal['item_ids'], dtype=np.int64))
    rows.append({
        'motif': motif,
        'graph_nnz_before': int(g0.nnz), 'graph_nnz_after': int(g1.nnz),
        'max_abs_graph_delta': delta,
        'nnz_graph_delta': int((g1 - g0).nnz),
        'target_digest_equal_to_phase1': str(a0['content_digest']) == str(base['content_digest']),
        'p_unique': int(np.unique(p).size),
    })
    sys.path.pop(0)

report = {
    'schema': 'genrec.issue1035.cancellation/1',
    'statement': 'A symmetric-normalised motif graph S = D^-1/2 M D^-1/2 is invariant under '
                 'diagonal similarity M -> P M P, because the degree also becomes P^2 D. '
                 'CANP therefore cannot change targets whose Phase 1 builder re-normalises '
                 'after the potential is applied.',
    'rows': rows,
    'inert_motifs': [r['motif'] for r in rows if r['max_abs_graph_delta'] == 0.0],
    'active_motifs': [r['motif'] for r in rows if r['max_abs_graph_delta'] != 0.0],
}
(ROOT/'results/research/issue1035/cancellation_proof.json').write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({'inert': report['inert_motifs'], 'active': report['active_motifs']}, indent=2))
