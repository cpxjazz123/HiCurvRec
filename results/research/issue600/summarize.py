from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
rows=[('开放分叉 wedge','#550','issue550',0.223158),('三角闭合 triangle','#551','issue551',0.048826),('四节点环形 4-cycle','#553','issue553',0.09117365628480911),('有向传递 FFL','#498/#600','issue600/ffl',0.04396297410130501),('双向连接 reciprocal','#500/#600','issue600/recip',0.061264581978321075)]
def load(tag):
 p=(ROOT/'results/research/issue600'/f'curvdiff_stats_{tag.split("/")[-1]}.json') if '/' in tag else (ROOT/'results/research'/tag/'curvdiff_stats.json')
 return json.loads(p.read_text())
rows_out=[]
for zh,name,tag,audit in rows:
 d=load(tag); a=d['audit']['audits']; sv=a['svd32']['raw']; c0=a['zero_curvature']['raw']; ad=a['adaptive']['raw']; iso=a['adaptive']['isotropic']
 rows_out.append({'motif_zh':zh,'motif':name,'coverage':d['coverage'],'effective_nodes':d['valid_nodes'],'audit_loss':audit,'curvatures':d['curvatures'],'svd32':{'log':sv['log_distortion'],'rel':sv['relative_error_mean'],'spearman':sv['spearman']},'c0':{'log':c0['log_distortion'],'rel':c0['relative_error_mean'],'spearman':c0['spearman']},'adaptive':{'log':ad['log_distortion'],'rel':ad['relative_error_mean'],'spearman':ad['spearman']},'adaptive_iso':{'log':iso['log_distortion'],'rel':iso['relative_error_mean'],'spearman':iso['spearman']},'c0_log_reduction_pct':(c0['log_distortion']-ad['log_distortion'])/c0['log_distortion']*100})
md=['# RQ2 five-motif unified comparison','', '| 模体 | 覆盖 | 有效点 | Audit Loss | c1..c4 | SVD log/rel | c=0 log/rel | adaptive log/rel | vs c=0 log | iso adaptive log/rel |','|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
for r in rows_out:
 md.append(f"| {r['motif_zh']} ({r['motif']}) | {r['coverage']:.4f} | {r['effective_nodes']} | {r['audit_loss']:.6f} | {', '.join(f'{x:.4f}' for x in r['curvatures'])} | {r['svd32']['log']:.6f} / {r['svd32']['rel']:.4f} | {r['c0']['log']:.6f} / {r['c0']['rel']:.4f} | {r['adaptive']['log']:.6f} / {r['adaptive']['rel']:.4f} | {r['c0_log_reduction_pct']:+.2f}% | {r['adaptive_iso']['log']:.6f} / {r['adaptive_iso']['rel']:.4f} |")
(Path('results/research/issue600/FIVE_MOTIF_TABLE.md')).write_text('\n'.join(md)+'\n')
(Path('results/research/issue600/motif_summary.json')).write_text(json.dumps(rows_out,indent=2)+'\n')
print('\n'.join(md))
