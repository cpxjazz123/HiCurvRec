"""Issue #991 Phase 1: serial Stage2 -> Stage3 -> R2 -> Stage4 for five motifs."""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PY3 = "/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10"
LOG = (OUT / "CAMPAIGN.log").open("a", buffering=1)
RESULT = OUT / "PHASE2_RAW.json"

MOTIFS = [
    ("wedge", "TIGER_2018_graphwedge_geokernel_v22_rq"),
    ("m4", "TIGER_2018_graphm4_geokernel_v20_rq"),
    ("m3", "TIGER_2018_graphm3_geokernel_v23_rq"),
    ("recip_k64", "TIGER_2018_graphrecip_geokernel_v23_rq"),
    ("ffl", "TIGER_2018_graphffl_geokernel_v23_rq"),
]

def log(msg):
    line = time.strftime("%Y-%m-%dT%H:%M:%S ") + str(msg)
    print(line, flush=True); LOG.write(line + "\n")

SERVERS = {
    "stage2": ROOT / "tools/stage2/server.py",
    "stage3": ROOT / "tools/stage3/server.py",
    "stage4": ROOT / "tools/stage4/server.py",
}

def call(tool, *args, timeout=1200):
    """One MCP tools/call against the owning server, one fresh stdio process."""
    tool = tool.removeprefix("mcp__").removeprefix("genrec_")
    if tool.startswith("stage2"):
        server, name = SERVERS["stage2"], tool
        arguments = {"source_dir": str(args[0])}
    elif tool.startswith("stage3"):
        server, name = SERVERS["stage3"], tool
        arguments = {"item_sids": str(args[0])}
    else:
        server, name = SERVERS["stage4"], "stage4_audit"
        arguments = {}
    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": name, "arguments": arguments}}
    try:
        done = subprocess.run(["/usr/bin/python3", str(server)],
                              input=json.dumps(req) + "\n", cwd=str(ROOT),
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "tool": tool}
    for line in (done.stdout or "").splitlines():
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        result = payload.get("result") or {}
        if "content" in result:
            text = result["content"][0].get("text", "")
            try:
                return json.loads(text)
            except ValueError:
                return {"error": "parse", "text": text[-800:]}
        if "error" in payload:
            return {"error": payload["error"]}
    return {"error": "empty", "stderr": (done.stderr or "")[-500:]}

def load():
    try: return json.loads(RESULT.read_text())
    except Exception: return {}

def save(data):
    tmp = RESULT.with_suffix(".tmp"); tmp.write_text(json.dumps(data, indent=2) + "\n"); tmp.replace(RESULT)

def wait_stage2(arm, timeout=2400):
    """Wait for a gated full run; a pre-gate completed state is not reused."""
    deadline = time.time() + timeout
    started = False
    stale_run = None
    last = None
    while time.time() < deadline:
        s = call("mcp__stage2_status", arm)
        status = s.get("status")
        gate = (s.get("determinism_gate") or {}).get("status")
        run_id = s.get("run_id")
        if (status, gate) != last:
            log(f"stage2 {arm}: {status} gate={gate} run={run_id}")
            last = (status, gate)
        if status == "completed" and gate == "passed" and run_id != stale_run:
            return s
        if not started and status in ("idle", "worker_gone", "exited_incomplete", "failed", "refused"):
            r = call("mcp__stage2_start", arm, timeout=300)
            log(f"stage2 start {arm}: started={r.get('started')} status={r.get('status')} refused={r.get('refused')}")
            started = True
            stale_run = run_id
        elif not started and status == "completed" and gate != "passed":
            # A completed run from before the gate (or from an older generation)
            # is not this calibration; start a fresh gated run.
            r = call("mcp__stage2_start", arm, timeout=300)
            log(f"stage2 restart {arm} (stale gate={gate}): started={r.get('started')} status={r.get('status')} refused={r.get('refused')}")
            started = True
            stale_run = run_id
        if status in ("failed", "refused") and started:
            return s
        time.sleep(20)
    return {"status": "timeout"}

def find_sid(status):
    result = Path(status.get("result_dir") or "")
    for cand in (result / "item_sids.json",):
        if cand.is_file(): return cand
    hits = list(result.rglob("item_sids.json")) if result.is_dir() else []
    return hits[0] if hits else None

def wait_stage3(sid, arm, timeout=7200):
    started = False; deadline = time.time() + timeout; last = None
    while time.time() < deadline:
        s = call("mcp__stage3_status", sid)
        status = s.get("status")
        if status != last:
            log(f"stage3 {arm}: {status} gate={(s.get('determinism_gate') or {}).get('status')} pid={s.get('pid')}"); last = status
        if status in ("idle", "unknown") and not started:
            r = call("mcp__stage3_start", sid, timeout=1800)
            log(f"stage3 start {arm}: started={r.get('started')} refused={r.get('refused')} gate={(r.get('determinism_gate') or {}).get('status')}")
            started = True
            if not r.get("started") and "already live" in str(r.get("refused") or ""):
                started = False
        if status in ("finished", "exited_incomplete"):
            return s
        time.sleep(20)
    return {"status": "timeout"}

def stage3_metrics(status):
    path = status.get("test_final")
    if not path or not Path(path).is_file():
        return {}
    d = json.loads(Path(path).read_text())
    return {k: d.get(k) for k in ("n_eval", "test_recall@5", "test_recall@10",
                                  "test_ndcg@5", "test_ndcg@10", "sid_sha256",
                                  "stage3_checkpoint_sha256", "layer_hits")}

def sid_stats(path):
    d = json.loads(Path(path).read_text())
    from collections import Counter
    items = list(d.values()) if isinstance(d, dict) else list(d)
    codes = []
    for v in items:
        if isinstance(v, dict): v = v.get("sid") or v.get("code") or v.get("SID") or v
        if isinstance(v, (list, tuple)) and len(v) >= 3: codes.append(tuple(int(x) for x in v[:3]))
    out = {"items": len(items), "parsed": len(codes)}
    for name, width in (("L1", 1), ("L2", 2), ("L3", 3)):
        uniq = len({c[:width] for c in codes}) if codes else 0
        out[name + "_unique"] = uniq
        out[name + "_collision"] = (1.0 - uniq / len(codes)) if codes else None
    return out

def upload(arm, generation=None):
    cmd = [PY3, str(ROOT / "results/research/issue139/upload_stage3.py"), arm]
    if generation: cmd += ["--generation", str(generation)]
    done = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=3600)
    tail = (done.stdout or "")[-1500:] + (done.stderr or "")[-500:]
    log(f"r2 {arm}: rc={done.returncode} tail={tail[-300:]}")
    return {"rc": done.returncode, "tag": tail.strip().splitlines()[-1] if tail.strip() else None}

def main():
    data = load()
    for key, arm in MOTIFS:
        node = data.setdefault(key, {"arm": arm})
        if node.get("stage3", {}).get("status") == "finished":
            continue
        log(f"=== {key} {arm}")
        s2 = wait_stage2(arm)
        s2 = call("mcp__stage2_status", arm)
        node["stage2"] = s2
        gate = s2.get("determinism_gate") or {}
        node["gate"] = gate.get("status")
        if s2.get("status") != "completed" or gate.get("status") != "passed":
            log(f"STOP {key}: stage2={s2.get('status')} gate={gate.get('status')}")
            save(data); return 1
        result_dir = Path(s2.get("result_dir") or "")
        gc = result_dir / "graphcoord_summary.json"
        node["graphcoord_summary"] = json.loads(gc.read_text()) if gc.is_file() else None
        sid = find_sid(s2)
        node["sid"] = str(sid) if sid else None
        if sid is None:
            log(f"STOP {key}: no item_sids.json"); save(data); return 1
        node["sid_stats"] = sid_stats(sid)
        s3 = wait_stage3(sid, arm)
        node["stage3"] = s3
        node["metrics"] = stage3_metrics(s3)
        if s3.get("status") != "finished":
            log(f"STOP {key}: stage3={s3.get('status')}"); save(data); return 1
        save(data)
        log(f"done {key}: {node['metrics']}")
    data = load()
    summary = {"schema": "genrec.issue1004.phase2_results/1",
               "note": "Stage4/R2 not run by issue #1004; test_final.json is the result; compare against issue #991 Phase 1",
               "n_eval": 24772, "motifs": {}}
    for key, arm in MOTIFS:
        node = data.get(key, {})
        metrics = node.get("metrics") or {}
        r10 = metrics.get("test_recall@10")
        n = metrics.get("n_eval") or 24772
        hits = round(r10 * n) if r10 is not None else None
        summary["motifs"][key] = {
            "arm": arm,
            "hits": hits,
            "r10": r10,
            "r5": metrics.get("test_recall@5"),
            "ndcg10": metrics.get("test_ndcg@10"),
            "ndcg5": metrics.get("test_ndcg@5"),
            "sid_sha256": metrics.get("sid_sha256"),
            "determinism_gate": node.get("gate"),
            "guards": {"sid": node.get("sid_stats"),
                       "graphcoord": {k: (node.get("graphcoord_summary") or {}).get(k)
                                      for k in ("collision", "occupancy", "raw_unique",
                                                "raw_total", "target_digest", "target_path",
                                                "target_coverage", "audit_loss")}},
            "test_final": (node.get("stage3") or {}).get("test_final"),
            "baseline_ref_single": hits,
            "S_single": (hits + 30) if hits is not None else None,
        }
    phase1_path = OUT.parent / "issue991" / "BASELINE_BATCH_PHASE1.json"
    phase1 = json.loads(phase1_path.read_text())["motifs"] if phase1_path.is_file() else {}
    for key, node in summary["motifs"].items():
        ref = phase1.get(key, {})
        base, target, hits = ref.get("hits"), ref.get("S_single"), node.get("hits")
        node["phase1"] = {"hits": base, "S_single": target, "r10": ref.get("r10"),
                          "sid_sha256": ref.get("sid_sha256"),
                          "target_path": (ref.get("guards", {}).get("graphcoord") or {}).get("target_path"),
                          "target_digest": (ref.get("guards", {}).get("graphcoord") or {}).get("target_digest")}
        node["delta_hits_vs_phase1"] = (hits - base) if (hits is not None and base is not None) else None
        if hits is None or base is None or target is None:
            verdict = "incomplete"
        elif hits >= target:
            verdict = "positive"
        elif hits > base:
            verdict = "partial"
        else:
            verdict = "negative"
        node["verdict_vs_S_single"] = verdict
        t2 = node.get("guards", {}).get("graphcoord") or {}
        node["target_lineage"] = {
            "phase2_path": t2.get("target_path"), "phase2_digest": t2.get("target_digest"),
            "phase1_path": node["phase1"]["target_path"], "phase1_digest": node["phase1"]["target_digest"],
            "same_digest": t2.get("target_digest") == node["phase1"]["target_digest"]}
    summary["phase1_source"] = str(phase1_path)
    (OUT / "PHASE2_RESULTS.json").write_text(json.dumps(summary, indent=2) + "\n")
    data["summary"] = summary["motifs"]; save(data)
    log("ALL DONE")
    return 0

if __name__ == "__main__":
    sys.exit(main())
