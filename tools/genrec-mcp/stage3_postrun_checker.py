#!/usr/bin/env python3
"""Issue #988: after a Stage3 run ends, run two 2-epoch deterministic probes.

Started detached by ``stage3_start``. It never reruns the formal 150-epoch
training. If this launch wrote no ``test_final.json`` the probe is reported as
``skipped``; a probe fault is ``failed`` and never rewrites the run's own status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--sid", required=True)
    p.add_argument("--launched-at", type=float, required=True)
    p.add_argument("--harness", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe-root", required=True)
    p.add_argument("--result-root", required=True)
    p.add_argument("--wait-seconds", type=float, default=12 * 3600)
    p.add_argument("--probe-timeout", type=float, default=3600)
    return p.parse_args()


def alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        return state != "Z"
    except (OSError, IndexError):
        return False


def sha_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def epoch_loss_sha(root: Path) -> str | None:
    """Hash the ordered (epoch, loss) stream; timestamps must not enter the hash."""
    files = list(root.rglob("training_metrics.jsonl"))
    if not files:
        return None
    path = max(files, key=lambda p: p.stat().st_mtime)
    digest = hashlib.sha256()
    seen = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("event") == "train" and "loss" in row:
            digest.update(repr((row.get("epoch"), row["loss"])).encode("utf-8"))
            digest.update(b"\n")
            seen += 1
    return digest.hexdigest() if seen else None


def tree_sha(root: Path) -> str | None:
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    files = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            files += 1
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest() if files else None


def test_final_for_launch(root: Path, since: float) -> Path | None:
    hits = []
    for path in root.rglob("test_final.json"):
        try:
            if path.stat().st_mtime >= since - 5.0:
                hits.append(path)
        except OSError:
            continue
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def write(out: Path, payload: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)


def main() -> int:
    args = parse()
    args.harness = str(Path(args.harness).resolve())
    args.probe_root = str(Path(args.probe_root).resolve())
    args.result_root = str(Path(args.result_root).resolve())
    out = Path(args.out).resolve()
    deadline = time.time() + args.wait_seconds
    while alive(args.pid) and time.time() < deadline:
        time.sleep(10)
    final = test_final_for_launch(Path(args.result_root) / args.variant, args.launched_at)
    if final is None:
        write(out, {"schema": "genrec.stage3.postrun/1", "status": "skipped",
                    "reason": "no test_final.json written by this launch",
                    "pid": args.pid, "variant": args.variant,
                    "launched_at": args.launched_at,
                    "checked_at": time.time()})
        return 0
    runs = []
    for index in (1, 2):
        run_root = Path(args.probe_root) / f"run{index}"
        run_root.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "GENREC_DETERMINISTIC": "1", "GENREC_SINGLE_GPU": "1",
               "GENREC_STAGE3_LAUNCHED": "1", "DETERMINISM_SEED": "42",
               "GENREC_DET_PROBE_OUT": str(run_root)}
        cmd = [sys.executable, args.harness]
        try:
            done = subprocess.run(cmd, env=env, cwd=str(Path(args.harness).parent),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=args.probe_timeout)
            code, tail = done.returncode, done.stdout[-2000:]
        except (OSError, subprocess.SubprocessError) as exc:
            code, tail = -1, str(exc)
        runs.append({
            "run": index,
            "exit_code": code,
            "epoch_loss_sha": epoch_loss_sha(run_root),
            "checkpoint_sha": tree_sha(run_root / "ckpt"),
            "out": str(run_root),
            "log_tail": tail,
        })
    first, second = runs[0], runs[1]
    compare = {
        "epoch_loss_sha": first["epoch_loss_sha"] is not None
        and first["epoch_loss_sha"] == second["epoch_loss_sha"],
        "checkpoint_sha": first["checkpoint_sha"] is not None
        and first["checkpoint_sha"] == second["checkpoint_sha"],
    }
    passed = all(compare.values()) and all(run["exit_code"] == 0 for run in runs)
    write(out, {"schema": "genrec.stage3.postrun/1",
                "status": "passed" if passed else "failed",
                "epochs": 2, "variant": args.variant, "sid": args.sid,
                "launched_at": args.launched_at,
                "test_final": str(final), "compare": compare, "runs": runs,
                "checked_at": time.time()})
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
