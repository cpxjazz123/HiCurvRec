from pathlib import Path
import json
D=Path('results/research/issue1090'); p1=json.loads((D/'PHASE1_M4_LAYER_HITS.json').read_text()) if (D/'PHASE1_M4_LAYER_HITS.json').exists() else json.loads(Path('results/research/issue1087/PHASE1_M4_LAYER_HITS.json').read_text())
e=json.loads((D/'STAGE3_EVIDENCE.json').read_text()); h=e['layer_hits']; rows=['L1','L2','L3','full','L1_first_loss','L2_first_loss','L3_first_loss']
comp={'schema':'genrec.issue1090.comparison/1','phase1':p1,'v1':{'full':1970,'L1':11667,'L2':3615,'L3':2473,'L3_given_L2':0.6840940525587829},'m4_v2':h,'delta_vs_phase1':{k:h[k]-p1[k] for k in rows+['L2_given_L1','L3_given_L2']},'recall':{'phase1':0.08158404650411755,'m4_v2':e['metrics']['test_recall@10'],'delta':e['metrics']['test_recall@10']-0.08158404650411755},'positive':bool(h['full']>2021 and h['L1']>=10360 and h['L2']>=3345 and h['L3_given_L2']>0.6840940525587829)}
(D/'STAGE3_COMPARISON.json').write_text(json.dumps(comp,indent=2)+'\n'); print(json.dumps(comp,indent=2))
