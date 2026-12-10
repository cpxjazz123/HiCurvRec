"""Issue #1035: build the five CANP targets and a target-level diagnostic."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT=Path('.').resolve()
MOTIFS=('m3','ffl','wedge','m4','recip')
diag={}
for m in MOTIFS:
    d=ROOT/f'stage2_RQ-VAE/TIGER_2018_graph{m}_geokernel_u1_canp_rq'
    sys.path.insert(0,str(d))
    spec=importlib.util.spec_from_file_location('u1_'+m,d/f'geokernel_u1_{m}.py')
    W=importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
    arrays,identity=W.build_target()
    saved_target,saved_identity=W.save_target(arrays,identity)
    ident=W.load_identity()
    cal=W.load_calibration()
    p_raw=W.C.potentials(cal['curvatures'], W.C.curvature_score(cal['raw'],cal['curvatures'],cal['block_scales']), cal['valid'])
    weighted=W.C.weighted_adjacency(W.load_graph(),p_raw)
    graph=W.load_graph()
    base=W.M.build_arrays(graph,cal['item_ids'])
    x=np.asarray(arrays['coords'],dtype=np.float64); b=np.asarray(base['coords'],dtype=np.float64)
    valid=np.asarray(arrays['valid'],dtype=bool)
    u,_,vt=np.linalg.svd(x[valid].T@b[valid]); resid=x[valid]@u@vt-b[valid]
    proc=float(np.linalg.norm(resid)/max(np.linalg.norm(b[valid]),1e-30))
    diag[m]={
      'kappa':identity['kappa'],'gamma':identity['gamma'],'c0':identity['c0'],'z_clip':identity['z_clip'],
      'p_min':identity['p_min'],'p_median':identity['p_median'],'p_max':identity['p_max'],
      'z_abs_max':identity['z_abs_max'],'weights_min':identity['weights_min'],'weights_max':identity['weights_max'],
      'edges':identity['edges'],'valid':identity['valid'],'kernel_active':identity['kernel_active'],
      'degenerate':identity['degenerate'],'target_sha256':ident['target_sha256'],
      'target_digest':identity['target_digest'],
      'p_unique':int(np.unique(p_raw).size),'nondegenerate':bool(np.unique(p_raw).size>1),
      'coords_finite':bool(np.isfinite(x[valid]).all()),
      'procrustes_vs_baseline':proc,
      'potential_stage':identity.get('potential_stage'),
      'operator_delta_nnz':identity.get('operator_delta_nnz'),
      'curvature_norm':float(np.linalg.norm(cal['curvatures'])),
      'calibration_sha256':__import__('hashlib').sha256(Path(cal['path']).read_bytes()).hexdigest(),
    }
    print(m,'kappa',round(diag[m]['kappa'],4),'p',round(diag[m]['p_min'],4),round(diag[m]['p_median'],4),round(diag[m]['p_max'],4),
          'unique_p',diag[m]['p_unique'],'proc',round(proc,4),'valid',diag[m]['valid'])
    sys.path.pop(0)
(ROOT/'results/research/issue1036/canp_diag.json').write_text(json.dumps({
  'schema':'genrec.issue1035.canp_diag/1','constants':{'C0':1.0,'gamma':0.35,'Z':2.5,'EPS':1e-12},
  'motifs':diag},indent=2)+"\n")
print('written')
