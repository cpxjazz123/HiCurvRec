"""Compare the two real 2-epoch Stage3 probe runs recorded under probes/E2E."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def epoch_loss_sha(root):
    files = list(root.rglob("training_metrics.jsonl"))
    if not files:
        return None
    digest = hashlib.sha256()
    seen = 0
    for line in max(files, key=lambda p: p.stat().st_mtime).read_text().splitlines():
        import json as _json
        try:
            row = _json.loads(line)
        except ValueError:
            continue
        if row.get("event") == "train" and "loss" in row:
            digest.update(repr((row.get("epoch"), row["loss"])).encode())
            digest.update(b"\n")
            seen += 1
    return digest.hexdigest() if seen else None


def tree_sha(root):
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    files = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            files += 1
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest() if files else None


codes = json.loads((HERE / "probes" / "E2E" / "exit_codes.json").read_text())
runs = []
for index in (1, 2):
    root = HERE / "probes" / "E2E" / f"run{index}"
    log = HERE / "probes" / "E2E" / f"run{index}.log"
    runs.append({
        "run": index,
        "exit_code": codes[f"run{index}"],
        "epoch_loss_sha": epoch_loss_sha(root),
        "checkpoint_sha": tree_sha(root / "ckpt"),
        "out": str(root),
        "log_tail": log.read_text(errors="replace")[-1500:] if log.is_file() else "",
    })
compare = {key: runs[0][key] is not None and runs[0][key] == runs[1][key]
           for key in ("epoch_loss_sha", "checkpoint_sha")}
payload = {"schema": "genrec.issue988.e2e_stage3/1", "epochs": 2,
           "compare": compare,
           "status": "passed" if all(compare.values()) else "failed",
           "runs": runs}
(HERE / "E2E_STAGE3.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload["compare"], indent=2))
