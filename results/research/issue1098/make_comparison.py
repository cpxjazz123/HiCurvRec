from pathlib import Path
import json
D=Path('results/research/issue1098'); p1=json.loads((D/'PHASE1_RECIP_LAYER_HITS.json').read_text()); e=json.loads((D/'STAGE3_EVIDENCE.json').read_text()); h=e['layer_hits']; rows=['L1','L2','L3','full','L1_first_loss','L2_first_loss','L3_first_loss']
comp={'schema':'genrec.issue1098.comparison/1','phase1':p1,'v36':{'full':2142,'L1':13141,'L2':4723,'L3':3101,'L3_given_L2':0.6565742113063731},'v38':{'full':2096,'L1':11408,'L2':3623,'L3':2685,'L3_given_L2':0.7410985371239305},'v39':h,'delta_vs_phase1':{k:h[k]-p1[k] for k in rows+['L2_given_L1','L3_given_L2']},'l1_loss':p1['L1']-h['L1'],'recall':{'phase1':0.08622638511233677,'v39':e['metrics']['test_recall@10'],'delta':e['metrics']['test_recall@10']-0.08622638511233677},'positive':bool(h['full']>2136)}
(D/'STAGE3_COMPARISON.json').write_text(json.dumps(comp,indent=2)+'\n'); print(json.dumps(comp,indent=2))
