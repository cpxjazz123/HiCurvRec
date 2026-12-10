"""Issue #1019 SID-layer metrics from item_sids.json (no training)."""
import json, sys
from pathlib import Path

def metrics(path):
    data=json.loads(Path(path).read_text())
    rows={k:tuple(v) for k,v in data.items()}
    n=len(rows); levels=[]
    for i in range(3):
        codes=[v[i] for v in rows.values() if len(v)>i]
        uniq=len(set(codes)); c=1-uniq/max(n,1)
        levels.append({"level":i+1,"unique":uniq,"collision":c})
    triples={tuple(v[:3]) for v in rows.values() if len(v)>=3}
    full=len({tuple(v) for v in rows.values()})
    return {"items":n,"levels":levels,"l3_collision":1-len(triples)/max(n,1),
            "full_unique":full,"sid_sha256":__import__('hashlib').sha256(Path(path).read_bytes()).hexdigest()}

if __name__=="__main__":
    print(json.dumps({p:metrics(p) for p in sys.argv[1:]},indent=2))
