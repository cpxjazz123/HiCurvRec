"""The one way a Stage 2 candidate is started.

A candidate does not fork ``torchrun`` itself. It calls :func:`launch`, which
owns the port, the world size, the working directory and the log. That removes
three classes of failure at once: a candidate that hardcodes a port collides with
another job, a candidate that forks from a directory the framework later replaces
dies mid-run, and a candidate that logs next to its source writes outside the
result directory that everything else reads from.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from . import contract
from . import graph_batches


class LaunchRefused(contract.ContractError):
    """The host cannot satisfy the frozen launch contract; nothing was started."""


#: Owner rule (2026-11-29): parallel Stage2 candidates are allowed (CLAUDE.md §19d0b0b); only a
#: second run of the *same* arm is refused, and each arm derives its own master port so two
#: concurrent torchrun rendezvous never fight over one bind. The four-card world size and the
#: result-directory contract stay frozen.
SERIAL_LOCK = Path(__file__).resolve().parents[3] / "results" / "research" / "stage2_serial.lock"


def arm_of(entry: Path | str) -> str:
    """The Stage2 arm a launch belongs to: the tree name (or the frozen snapshot's arm)."""
    entry = Path(entry).resolve()
    return entry.parent.parent.name if entry.parent.name == "src" else entry.parent.name


def serial_lock_for(arm: str) -> Path:
    """The per-arm slot: one live run per arm, any number of different arms."""
    return SERIAL_LOCK.parent / ("stage2_serial_%s.lock" % str(arm))


def stage2_port_for(arm: str) -> int:
    """The frozen base port plus a deterministic per-arm offset (never a random port)."""
    import zlib
    return int(contract.STAGE2_PORT) + zlib.crc32(str(arm).encode("utf-8")) % 1000


def required_world_size() -> int:
    """One rank when the single-card branch was requested, else the frozen four."""
    return 1 if in_single_card_mode() else int(contract.WORLD_SIZE)


def assert_four_cards(visible: int, required: int | None = None) -> None:
    required = required_world_size() if required is None else int(required)
    visible = int(visible)
    if visible < required:
        raise LaunchRefused(
            "Stage2 needs %d visible cards and this host shows %d; with fewer than %d "
            "cards the launcher selects the single-card branch, which still needs one card"
            % (required, visible, int(contract.WORLD_SIZE)))


def _pid_alive(pid: int) -> bool:
    if int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def acquire_serial(lock: Path, pid: int, alive=_pid_alive, label: str = "Stage2") -> Path:
    """Take the arm's Stage2 slot; refuse when a live run of that arm already holds it.

    A lock whose pid is gone is stale (a killed or crashed run) and is replaced rather than
    blocking the host forever.
    """
    lock = Path(lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.is_file():
        text = lock.read_text(encoding="utf-8").strip()
        try:
            holder = int(text.split()[0])
        except (ValueError, IndexError):
            holder = 0
        if holder and alive(holder):
            raise LaunchRefused(
                "another run of %s is already live (pid %d, lock %s); concurrent Stage2 "
                "candidates are allowed only across different arms (§19d0b0b)"
                % (label, holder, lock))
    lock.write_text("%d\n" % int(pid), encoding="utf-8")
    return lock


def release_serial(lock: Path, pid: int) -> None:
    lock = Path(lock)
    if not lock.is_file():
        return
    text = lock.read_text(encoding="utf-8").strip()
    try:
        holder = int(text.split()[0])
    except (ValueError, IndexError):
        holder = -1
    if holder in (int(pid), -1):
        lock.unlink()


def _stage2_python() -> str:
    """The frozen Stage2 interpreter, never the stdlib-only MCP worker's Python."""
    return str(getattr(contract, "STAGE2_PYTHON", sys.executable))


def _warm_daemon_command(daemon: Path) -> list[str]:
    return [_stage2_python(), str(daemon)]


def warm_daemon_env() -> dict:
    """The resident daemon's environment: mark it so the bootstrap skips CUDA.

    A CUDA context in the daemon parent makes the trainer forks illegal; the
    marker lets sitecustomize keep the CPU/Torch determinism without calling
    ``torch.cuda.is_available()`` (#1014).
    """
    return {**os.environ, "GENREC_WARM_DAEMON": "1"}


def _stage2_warm_run(entry: Path, env: dict, result_dir: Path, log_path: Path):
    """Single-card warm path: fork the trainer from the resident Stage 2 daemon.

    Returns the child's exit code, or None when the warm path is unavailable so the
    caller falls back to torchrun. The daemon is ensured first (single instance).
    """
    import socket as _socket
    import subprocess as _sp
    import time as _time

    path = "/dev/shm/genrec-stage2-warm.sock"
    daemon = contract.resolve_root(entry) / "tools" / "research" / "stage2" / "warm_daemon.py"

    def alive():
        if not os.path.exists(path):
            return False
        try:
            with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as probe:
                probe.settimeout(1.0)
                probe.connect(path)
            return True
        except Exception:
            return False

    if not alive():
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass
        for pid_text in os.popen("pgrep -f 'research/stage2/warm_daemon.py'").read().split():
            try:
                os.kill(int(pid_text), 15)
            except Exception:
                pass
        warm_log = str(Path(log_path).parent / "warm_daemon.log")
        command = _warm_daemon_command(daemon)
        if not Path(command[0]).is_file():
            return None
        with open(warm_log, "ab") as handle:
            _sp.Popen(command, stdout=handle, stderr=_sp.STDOUT,
                      start_new_session=True, env=warm_daemon_env())
        deadline = _time.time() + 180
        while _time.time() < deadline and not alive():
            _time.sleep(2.0)
        if not alive():
            return None
    # The frozen execution_entry wires the trainer's RESULT/OUTPUT paths and calls
    # main() when it runs as a child rank; RANK=0 makes the daemon child take that
    # branch instead of re-entering launcher.launch (which holds the serial lock).
    request_env = {k: v for k, v in env.items() if isinstance(v, str)}
    request_env.update({"GENREC_SINGLE_GPU": "1", "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"})
    payload = json.dumps({"script": str(entry), "cwd": str(result_dir),
                          "env": request_env, "log": str(log_path),
                          "banner": "[warm fork] stage2 single-card"}).encode() + b"\n"
    try:
        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as sock:
            sock.settimeout(7200.0)
            sock.connect(path)
            sock.sendall(payload)
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = sock.recv(65536)
                if not chunk:
                    return None
                buf += chunk
        reply = json.loads(buf.decode())
        return int(reply["rc"]) if "rc" in reply else None
    except Exception:
        return None


def launch(entry: Path | str, result_dir: Path | str, *, port: int | None = None,
           world_size: int | None = None, env_extra: dict | None = None,
           python: str | None = None, log_name: str = "train_migrated.log") -> int:
    """Start the four ranks of one candidate and wait for them.

    The child processes run with the RESULT directory as their working directory
    and with the frozen port, world size and thread limits. The return value is
    the exit code of the launcher, so a caller can decide what to do with a
    failure without guessing.
    """
    entry = Path(entry).resolve()
    result_dir = Path(result_dir).resolve()
    if not entry.is_file():
        raise contract.ContractError("the entry point does not exist: " + str(entry))
    # Owner rule: four-card DDP, and one live run per arm (different arms may run concurrently,
    # §19d0b0b). Both are checked before anything is
    # written into the result directory, so a refused launch leaves no partial state.
    world_size = required_world_size() if world_size is None else int(world_size)
    assert_four_cards(_visible_cards(env_extra))
    if int(world_size) != required_world_size():
        raise LaunchRefused(
            "Stage2 runs at world_size=%d; %d was requested" % (required_world_size(), int(world_size)))
    frozen = entry.parent.name == "src" and "_runs" in entry.parts
    if frozen:
        from tools.stage2_runtime.run_workspace import check_run_admission, load_run
        workspace = entry.parent.parent / "workspace.json"
        identity = json.loads(workspace.read_text(encoding="utf-8"))
        repo = contract.resolve_root(entry)
        run = load_run(repo, identity["run_id"], identity["arm"])
        if Path(run["entry"]) != entry or Path(run["result"]) != result_dir:
            raise LaunchRefused("immutable launcher paths cross run generations")
        check_run_admission(repo, run)
    # Diagnostic entries collect the credential; only the formal trainer consumes it.
    if not frozen and entry.name == "train_rqvae.py":
        from tools.stage2_runtime.training_admission import check_receipt, required
        if required(entry.parent):
            check_receipt(contract.resolve_root(entry), entry.parent)
    lock = acquire_serial(serial_lock_for(arm_of(entry)), os.getpid(), label=arm_of(entry))
    result_dir.mkdir(parents=True, exist_ok=True)
    logs = result_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    # Never repair the snapshot after its admission/source inventory was frozen.
    # Issue #230: hand the trainer an epoch order that carries whole graphlet instances.
    # The framework owns batching (§66); a tree that does not read the file is unaffected.
    order = graph_batches.install(result_dir, universe=_universe(entry))
    if order is not None:
        (result_dir / "graph_batch_order.json").write_text(
            json.dumps({"path": str(order), "seed": graph_batches.DEFAULT_SEED}, indent=1),
            encoding="utf-8")
    interpreter = python or _stage2_python()
    if not Path(interpreter).is_file():
        raise contract.ContractError("Stage2 interpreter does not exist: " + str(interpreter))
    torchrun = Path(interpreter).with_name("torchrun")
    if not torchrun.is_file():
        raise contract.ContractError("torchrun is not next to " + interpreter)
    command = [str(torchrun), "--master_addr=127.0.0.1", "--nproc_per_node=" + str(int(world_size)),
               "--master_port=" + str(int(port if port is not None else stage2_port_for(arm_of(entry)))),
               str(entry)]
    if order is not None:
        env_extra = dict(env_extra or {})
        env_extra["GENREC_GRAPH_BATCH_ORDER"] = str(order)
    env = contract.launch_env(env_extra)
    log_path = logs / log_name
    try:
        if frozen:
            run = load_run(repo, identity["run_id"], identity["arm"])
            check_run_admission(repo, run)
        elif entry.name == "train_rqvae.py" and required(entry.parent):
            check_receipt(contract.resolve_root(entry), entry.parent)
        warm_rc = _stage2_warm_run(entry, env, result_dir, log_path) if int(world_size) == 1 else None
        if warm_rc is None:
            with log_path.open("w", encoding="utf-8") as sink:
                completed = subprocess.run(command, cwd=str(result_dir), env=env,
                                           stdout=sink, stderr=subprocess.STDOUT)
            returncode = int(completed.returncode)
        else:
            returncode = int(warm_rc)
        if returncode == 0 and not _bind_checkpoint_provenance(entry, result_dir):
            _record_unprovenanced(entry, result_dir)
    finally:
        release_serial(serial_lock_for(arm_of(entry)), os.getpid())
    return int(returncode)


def embeddings_of(entry: Path) -> Path | None:
    """Public: the stage1 embedding path declared by the entry's trainer."""
    return _embeddings_of(entry)


def _embeddings_of(entry: Path) -> Path | None:
    """The stage1 embeddings file the candidate's own source declares."""
    import re
    for candidate in (entry.parent / "train_rqvae.py", entry):
        if not candidate.is_file():
            continue
        match = re.search(r'EMBEDDING_FILE\s*=\s*REPO_ROOT((?:\s*/\s*"[^"]+")+)',
                          candidate.read_text(encoding="utf-8"))
        if match:
            parts = re.findall(r'"([^"]+)"', match.group(1))
            return contract.resolve_root(entry).joinpath(*parts)
    return None


def _bind_checkpoint_provenance(entry: Path, result_dir: Path) -> bool:
    """Write the executed-run identity into the checkpoint the trainer just saved.

    Old candidate trees (the r48k2 line) save a bare state_dict, so the Stage3 export
    gate cannot trace the weights to an admitted run. The launcher is the only launch
    path and knows the immutable snapshot's workspace, so it records the true identity
    here (run_id, source tree, candidate and infrastructure source hashes) and lets
    export_check rewrite the manifest -- nothing is invented; a failure leaves the
    checkpoint untouched for the gate to refuse. Returns whether the checkpoint now
    carries a binding.
    """
    frozen = entry.parent.name == "src" and "_runs" in entry.parts
    workspace = entry.parent.parent / "workspace.json"
    checkpoint = Path(result_dir) / "rqvae_best.pth"
    if not frozen or not workspace.is_file() or not checkpoint.is_file():
        return False
    try:
        import torch
        from tools.stage2_runtime.archive_audit import imported_repo_sources, source_hashes

        identity = json.loads(workspace.read_text(encoding="utf-8"))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            payload = {"state_dict": payload}
        if payload.get("run_id") and payload.get("provenance"):
            return True
        root = contract.resolve_root(entry)
        src = Path(identity["source"])
        payload["run_id"] = identity["run_id"]
        payload["source_tree"] = str(src.relative_to(root))
        payload["provenance"] = {
            "candidate_sources": source_hashes(src),
            "infrastructure_sources": imported_repo_sources(src, root),
        }
        torch.save(payload, checkpoint)
        sid = Path(result_dir) / "item_sids.json"
        embeddings = _embeddings_of(entry)
        if sid.is_file() and embeddings is not None:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
            subprocess.run(
                [sys.executable, "-m", "tools.stage2_identity.export_check",
                 "--sid", str(sid), "--rewrite", "--tree", str(src),
                 "--embeddings", str(embeddings)],
                cwd=str(root), env=env, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=1800, check=False)
        return True
    except Exception:  # noqa: BLE001 - the gate refuses an untraceable checkpoint
        return False


def _record_unprovenanced(entry: Path, result_dir: Path) -> None:
    """Leave a machine-readable reason beside an unbound direct-launch result.

    The checkpoint is still evidence of the weights, but it cannot be certified as
    an immutable generation.  Recording the exact recovery command is the difference between a silent
    success and a known-unarchivable result.
    """
    checkpoint = Path(result_dir) / "rqvae_best.pth"
    if not checkpoint.is_file():
        return
    marker = Path(result_dir) / "PROVENANCE_MISSING.json"
    arm = arm_of(entry)
    record = {
        "schema": "genrec.stage2.provenance_missing/1",
        "arm": arm,
        "entry": str(entry),
        "result_dir": str(Path(result_dir)),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "reason": "launch did not start from an immutable _runs workspace",
        "rebind": ("python -m tools.stage2_runtime.rebind_top_level_run %s "
                   "--generation <stage3-generation>" % arm),
    }
    marker.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def in_single_card_mode(env_extra: dict | None = None) -> bool:
    """Probe the visible cards unless the caller explicitly forced a layout (owner request).

    Four or more cards use the frozen 4-rank recipe; 1-3 use the single-card branch;
    zero cards are refused by ``assert_four_cards``.
    """
    forced = os.environ.get(contract.SINGLE_GPU_ENV)
    if forced is not None and forced.strip() != "":
        return forced.strip() not in ("0", "false", "False")
    return _visible_cards(env_extra) < int(contract.WORLD_SIZE)


def is_child_rank() -> bool:
    """Whether this process is one of the ranks the launcher started."""
    return int(os.environ.get("RANK", -1)) >= 0


def _universe(entry: Path) -> int:
    """The number of items the trainer will iterate: its own embedding row count."""
    import numpy as np
    root = contract.resolve_root(entry)
    array = np.load(Path(root).joinpath(*contract.DATA_FILES["embeddings"]), mmap_mode="r")
    return int(array.shape[0])


def _visible_cards(env_extra: dict | None) -> int:
    """How many cards this launch will actually see, honouring CUDA_VISIBLE_DEVICES."""
    override = (env_extra or {}).get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    if override is not None and str(override).strip() != "":
        return len([part for part in str(override).split(",") if part.strip() != ""])
    try:
        import torch
        return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001 - a host without torch cannot give four cards
        return 0
