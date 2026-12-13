"""Issue #1156: Phase-1 L1/L2/L3/full hits from the in-test decode trace."""
import json
from pathlib import Path
import numpy as np
T=Path('results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-53-27/decode_trace.npz')
z=np.load(T)
l1=int(z['L1_survived'].sum()); l2=int(z['L2_survived'].sum()); l3=int(z['L3_survived'].sum()); full=int(z['hit'].sum()); n=int(len(z['hit']))
out={'schema':'genrec.issue1156.baseline_layers/1','trace':str(T),'n_eval':n,'L1':l1,'L2':l2,'L3':l3,'full':full,
     'L2|L1':l2/l1 if l1 else None,'L3|L2':l3/l2 if l2 else None,'full|L3':full/l3 if l3 else None}
Path('results/research/issue1156/BASELINE_LAYERS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
