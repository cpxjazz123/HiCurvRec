#!/usr/bin/env python3
"""GeneRec MCP Stage2/Stage3 process service (stdlib only).

Stage2 requires source-bound independent Agent-authored executable tests via
verification_id, followed by a real one-epoch trainer gradient/DDP smoke;
no historical admission path grants launch permission.
Stage3 retains its frozen evaluation protocol and existing status tools.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "genrec-mcp"
SERVER_VERSION = "1.0.0"

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
STAGE2_ROOT = REPO / "stage2_RQ-VAE"
RESULT2_ROOT = REPO / "results/stage2_RQ-VAE"
STAGE3_DIR = REPO / "stage3_T5Train"
RESULT3_ROOT = REPO / "results/stage3_T5Train"

PY2 = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"

# Issue #987: every MCP-launched child is deterministic by default. The opt-out is
# explicit and must be visible in the status payloads.
if os.environ.get("GENREC_ALLOW_NONDETERMINISTIC") != "1":
    os.environ.setdefault("GENREC_DETERMINISTIC", "1")
    os.environ.setdefault("DETERMINISM_SEED", "42")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _det_boot = str(REPO / "tools" / "research" / "determinism")
    if _det_boot not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        os.environ["PYTHONPATH"] = _det_boot + os.pathsep + os.environ.get("PYTHONPATH", "")
PY3 = "/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10"

STAGE2_ARTIFACTS = ("rqvae_best.pth", "sids_raw.npy", "sids_for_hgrec.npy", "item_sids.json")
# Where a retrain's previous artifacts are copied before they are overwritten.
STAGE2_ARCHIVE_ROOT = Path("/home/wlia0047/ar57/wenyu/artifact_archive")
# What every Stage2 tree must leave behind for Stage3 to run; sids_raw.npy only
# exists for the trees that dump the raw SID tensor, so it is not part of this set.
STAGE2_REQUIRED_ARTIFACTS = ("rqvae_best.pth", "sids_for_hgrec.npy", "item_sids.json")
# One real epoch on the tree's own data with the ramps active: long enough to see
# every active loss term reach an optimizer step, short enough to fail fast.
STAGE2_SMOKE_TIMEOUT_S = 3600
#: How long the four ranks have to prove themselves after the launch. The
#: trainer writes its metrics file when the run starts, so the file's existence
#: is the signal that the ranks are alive and past the point where a fork can
#: deadlock.
STAGE2_LIVENESS_TIMEOUT_S = 420
#: The frozen default rendezvous port of a Stage 2 job (mirrors the contract).
STAGE2_PORT_CONTRACT = 50202

STATE_DIR = Path(os.path.expanduser("~/.cache/genrec-mcp"))
# Generated framework drivers stay inside the repository (§86).
HARNESS_DIR = REPO / "results/research/_mcp_runtime"
STAGE2_SMOKE_CACHE_DIR = HARNESS_DIR / "smoke_cache"

# Per-user shard dumps are a protocol-side constant, not a caller switch: the arm
# this SID belongs to was evaluated with them on, and they do not change any
# metric (the reducer uses recall_sums/ndcg_sums/n_eval only).
STAGE3_PER_USER_DUMP = True

STAGE3_HEADER_KEYS = (
    "n_eval",
    "test_recall@5",
    "test_recall@10",
    "test_ndcg@5",
    "test_ndcg@10",
    "best_checkpoint",
)


# --------------------------------------------------------------------------
# process / filesystem helpers
# --------------------------------------------------------------------------
def proc_table() -> dict[int, str]:
    """pid -> cmdline for every readable process, without pgrep self-matching."""
    table: dict[int, str] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as handle:
                raw = handle.read()
        except OSError:
            continue
        if not raw:
            continue
        parts = [part for part in raw.decode("utf-8", "replace").split("\0") if part]
        if parts:
            table[pid] = " ".join(parts)
    return table


def stage_processes(script: Path) -> list[dict]:
    """Every live process whose command line contains this absolute script path.

    The path is matched in full, so a shell that merely mentions the name does
    not count, and our own pid is excluded.
    """
    needle = str(script)
    me = os.getpid()
    hits = []
    for pid, cmd in proc_table().items():
        if pid == me or needle not in cmd:
            continue
        if "/torchrun" in cmd:
            role = "torchrun"
        elif re.search(r"\bpython[0-9.]*\b\s+-u\s", cmd):
            role = "rank"
        else:
            role = "launcher"
        hits.append({"pid": pid, "role": role, "cmd": cmd})
    return sorted(hits, key=lambda hit: hit["pid"])





def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def state_path(stage: str) -> Path:
    return STATE_DIR / f"{stage}.json"


def load_state(stage: str) -> dict:
    path = state_path(stage)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(stage: str, payload: dict) -> None:
    """Write the state file atomically.

    A detached worker updates this file while stage2_status reads it, so a plain
    overwrite could hand a reader a half-written document.
    """
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = state_path(stage)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)

















def logical_env(cwd: Path) -> dict:
    """Child environment with PWD pinned to the directory the child runs in.

    /home/wlia0047/ar57 is a symlink to /fs04/ar57, so Path.cwd() resolves to
    the physical /fs04 path while $PWD keeps the logical /home path. Tools that
    derive expected paths from $PWD or that print them need the logical form.
    Pinning PWD is not a hyperparameter override: it only makes the child's view
    of its own directory match the hardcoded paths.
    """
    env = dict(os.environ)
    env["PWD"] = str(cwd)
    return env


# --------------------------------------------------------------------------
# GPU layout probe: how many cards a launched trainer can actually see
# --------------------------------------------------------------------------
STAGE2_NPROC = 4  # the multi-card layout every Stage2 tree is written for


def physical_gpu_indices() -> tuple[list[str], str]:
    """GPU indices present on this host, and where the list came from.

    ``nvidia-smi`` is the authoritative view; the ``/dev/nvidiaN`` device nodes
    are the fallback for hosts where the tool is not on PATH. Standard library
    only: the MCP server never imports torch.
    """
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if done.returncode == 0 and done.stdout.strip():
            indices = [line.strip() for line in done.stdout.splitlines() if line.strip()]
            if indices:
                return indices, "nvidia-smi"
    except (OSError, subprocess.SubprocessError):
        pass
    nodes = sorted(
        node.name[len("nvidia"):] for node in Path("/dev").glob("nvidia[0-9]*")
    )
    return nodes, "dev-nodes"


def probe_gpu_layout(required: int = STAGE2_NPROC) -> dict:
    """Count the CUDA devices a launched trainer sees, and pick the run mode.

    ``CUDA_VISIBLE_DEVICES`` is the contract CUDA itself follows, so it is what
    gets interpreted here: unset means every physical card, an empty value means
    none, and a list means exactly those entries (indexes that exist, or GPU
    UUIDs, which are taken at face value because they cannot be resolved to a
    node name cheaply). The mode is a launch fact, not a hyperparameter: the
    trainer's own batch scaling and launcher branch follow it.
    """
    present, source = physical_gpu_indices()
    csv = os.environ.get("CUDA_VISIBLE_DEVICES")
    if csv is None:
        requested = None
        visible = present
    elif csv.strip() == "":
        requested = []
        visible = []
    else:
        requested = [entry.strip() for entry in csv.split(",") if entry.strip()]
        known = set(present)
        visible = [entry for entry in requested if entry in known or entry.startswith("GPU-")]
    count = len(visible)
    return {
        "physical": present,
        "probe_source": source,
        "cuda_visible_devices": csv,
        "requested": requested,
        "visible": visible,
        "visible_count": count,
        "required": int(required),
        "mode": "ddp" if count >= required else ("single-gpu" if count else "none"),
    }


# --- Issue #220: one Stage2 arm per card -------------------------------------
def _smi(query: str) -> str | None:
    """One nvidia-smi query, or None when the tool is unavailable."""
    try:
        done = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def probe_card_usage() -> dict:
    """Which cards already carry a compute process, per nvidia-smi.

    Every process counts -- ours, another tree's, another tenant's. A card with
    any of them is not free for a new arm.
    """
    from tools.research.stage2 import gpu_alloc

    inventory_text = _smi("gpu=index,uuid")
    apps_text = _smi("compute-apps=gpu_uuid,pid")
    if inventory_text is None or apps_text is None:
        return {"usage": {}, "source": "unavailable"}
    inventory = gpu_alloc.parse_inventory(inventory_text)
    apps = gpu_alloc.parse_compute_apps(apps_text)
    return {"usage": gpu_alloc.card_usage(inventory, apps), "source": "nvidia-smi"}


def stage2_tracked_cards() -> dict[int, str]:
    """Cards claimed by live Stage2 runs, card -> tree name."""
    tracked: dict[int, str] = {}
    for path in sorted(STATE_DIR.glob("stage2__*.json")):
        try:
            state = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        card = state.get("assigned_card")
        if card is None:
            continue
        tree_name = path.stem.split("stage2__", 1)[-1]
        # A claim blocks its card from the moment it is written: the worker's pid
        # does not exist yet, and waiting for it let a second arm take the same
        # card (observed on TIGER_drq_D3 against TIGER_drq_D0).  Only a terminal
        # status, or a claim older than the frozen-run budget, frees the card.
        status = str(state.get("status") or "")
        terminal = status in {"stopped", "refused", "finished", "exited_incomplete",
                           "completed", "failed"}
        # The pre-worker claim carries no launched_at; its file mtime is the
        # claim time, so a fresh state file blocks the card just the same.
        stamp = state.get("launched_at") or path.stat().st_mtime
        recent = (time.time() - float(stamp)) < 2 * 3600
        if not terminal and recent:
            tracked[int(card)] = tree_name
    return tracked


def card_conflicts() -> dict[int, list[str]]:
    """Cards claimed by more than one live Stage2 run (must always be empty)."""
    from tools.research.stage2 import gpu_alloc

    return gpu_alloc.conflicts(list(stage2_tracked_cards().items()))


def allocate_stage2_card(visible: list) -> dict:
    """Pick the lowest card nobody holds; refuse when every card is taken."""
    from tools.research.stage2 import gpu_alloc

    indices = []
    for entry in visible:
        try:
            indices.append(int(entry))
        except (TypeError, ValueError):
            continue
    usage = probe_card_usage()
    tracked = stage2_tracked_cards()
    busy = {index: list(pids) for index, pids in usage["usage"].items()}
    for index, tree_name in tracked.items():
        busy.setdefault(index, []).append("stage2:" + tree_name)
    card = gpu_alloc.choose_card(indices, busy)
    if card is None:
        return {
            "card": None,
            "tracked": tracked,
            "usage_source": usage["source"],
            "refusal": (
                "every visible card already carries work, so this arm was not "
                "launched (one arm per card): " + gpu_alloc.describe(indices, busy)
            ),
        }
    return {"card": card, "tracked": tracked, "usage_source": usage["source"],
            "refusal": None, "busy": {k: v for k, v in busy.items() if v}}


def stage2_child_env(cwd: Path, layout: dict) -> dict:
    """Child environment: ``logical_env`` plus the mode this host was probed as.

    Only the mode travels; ``CUDA_VISIBLE_DEVICES`` is left exactly as the caller
    set it, so an operator who pinned one specific card is not overridden.
    """
    env = logical_env(cwd)
    env["GENREC_STAGE2_MODE"] = str(layout.get("mode") or "none")
    if layout.get("assigned_card") is not None:
        # One arm, one card: the smoke and the training both see only this index.
        env["CUDA_VISIBLE_DEVICES"] = str(int(layout["assigned_card"]))
    if layout.get("mode") == "single-gpu":
        env["GENREC_SINGLE_GPU"] = "1"
    else:
        # The trainers test this variable for truthiness, and the string "0" is
        # truthy: setting it to "0" would silently skip the four-rank launcher.
        env.pop("GENREC_SINGLE_GPU", None)
    return env


# The single-card launch contract a trainer has to declare: it reads this variable
# and skips the fixed 4-rank torchrun launcher when it says 1.
SINGLE_GPU_MARKER = re.compile(r'SINGLE_GPU_ENV\s*=\s*["\']GENREC_SINGLE_GPU["\']')


def tree_supports_single_gpu(tree: Path) -> bool:
    """Whether this tree's own trainer honours the single-card launch contract.

    A tree without the marker keeps a launcher that unconditionally forks
    ``torchrun --nproc_per_node=4`` over ``CUDA_VISIBLE_DEVICES=0,1,2,3``, so
    promising it a single card would only produce a doomed launch; the caller has
    to be told instead.
    """
    entry = tree / "train_rqvae.py"
    if not entry.is_file():
        return False
    try:
        text = entry.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return _single_card_capable_text(text)


#: How many Stage 2 jobs one card may host at the same time. The host has four
#: cards and each one fits several of these trainers, so the queue fills the
#: cards instead of leaving three quarters of the host idle.
STAGE2_JOBS_PER_GPU = 2

#: How a round dispatches its Stage 2 runs.
#:
#: "ddp4" (the frozen recipe): one candidate at a time on all four cards, so the
#: global batch is 4 x 1024 = 4096 and the measured epoch is the recipe's own.
#: "spread": one job per card, several candidates at once -- each with a global
#: batch of 1024, which is a *different* optimisation regime and makes the
#: comparison to the frozen baseline invalid. The speed difference is large:
#: 0.14 s/epoch on four cards against 1.5 s/epoch on one.
STAGE2_LAUNCH_STRATEGY = "ddp4"

#: The contract Stage2 budget (owner 2026-11-29: 1000 epochs on the 2018 data).
STAGE2_FROZEN_EPOCHS = 1000
#: How often a Stage 2 job may be put back into the queue after its worker
#: process died, before the job is failed.
MAX_STAGE2_JOB_ATTEMPTS = 3
#: Steps per epoch depend on the launch layout, and getting this wrong scales the
#: whole projection:
#:
#: * ``ddp4`` -- the frozen recipe -- puts one candidate on four cards, so the
#:   global batch is 4096 and one rank sees ``ceil(24556 / 4096) = 6`` steps;
#: * the single-card branch keeps a global batch of 1024, so one process sees
#:   ``ceil(24556 / 1024) = 24`` steps.
#:
#: The old single constant (24) described the single-card branch only, and with
#: the ddp4 strategy it inflated every projection by a factor of four: the first
#: #150 smoke projected 10.5 h for a run that took 1090 s.
STAGE2_TRAIN_ITEMS = 24556
STAGE2_BATCH_PER_RANK = 1024
STAGE2_FROZEN_WORLD_SIZE = 4
STAGE2_FROZEN_STEPS_PER_EPOCH_DDP4 = 6
STAGE2_FROZEN_STEPS_PER_EPOCH_SINGLE = 24
#: Kept for the callers that predate the split; it is the single-card figure.
STAGE2_FROZEN_STEPS_PER_EPOCH = STAGE2_FROZEN_STEPS_PER_EPOCH_SINGLE
#: A run that projects beyond this is a resource fact, not a scientific verdict.
STAGE2_COST_BUDGET_HOURS = 48.0


def project_frozen_run_cost(summary: dict | None) -> dict:
    """Project the frozen run from the measured smoke.

    The smoke runs the real trainer on the real data for a few steps, so its
    step time is the only honest cost probe available before the full run -- but
    two corrections are needed for it to mean anything:

    * the steps per epoch follow the launch layout (6 under ``ddp4``, 24 on the
      single-card branch), and
    * ``elapsed_s`` covers the whole smoke process -- interpreter start, the data
      and prior load, the DDP group and the first kernel launches -- so the
      per-step figure it yields is an **upper bound**. The measured epoch time of
      the real run (``project_from_metrics``) is the number to believe once the
      first epochs are on disk.
    """
    summary = summary or {}
    elapsed = summary.get("elapsed_s")
    steps = summary.get("steps")
    if not elapsed or not steps:
        return {"projected_hours": None, "reason": "the smoke reported no timing"}
    mode = str(summary.get("launch_mode") or "").lower()
    if mode.startswith("ddp"):
        steps_per_epoch = STAGE2_FROZEN_STEPS_PER_EPOCH_DDP4
    elif mode:
        steps_per_epoch = STAGE2_FROZEN_STEPS_PER_EPOCH_SINGLE
    else:
        steps_per_epoch = (STAGE2_FROZEN_STEPS_PER_EPOCH_DDP4
                           if STAGE2_LAUNCH_STRATEGY == "ddp4"
                           else STAGE2_FROZEN_STEPS_PER_EPOCH_SINGLE)
    per_step = float(elapsed) / float(steps)
    total_steps = STAGE2_FROZEN_EPOCHS * steps_per_epoch
    return {"projected_hours": per_step * total_steps / 3600.0,
            "per_step_s": per_step, "elapsed_s": elapsed, "steps": steps,
            "epochs": STAGE2_FROZEN_EPOCHS, "steps_per_epoch": steps_per_epoch,
            "launch_mode": mode or None,
            "upper_bound": True,
            "note": "per_step_s covers the smoke's whole start-up; the epoch time of "
                    "the real run replaces this estimate once epochs are recorded",
            "budget_hours": STAGE2_COST_BUDGET_HOURS}


def refresh_smoke_projection(smoke):
    """Re-derive a *stored* smoke projection with the current steps-per-epoch rule.

    The projection is written into the state file when the smoke runs, so a rule
    fixed after that (the ddp4 step count) would leave an old, wrong number on
    screen for a run that is already going. Recomputing it costs nothing and the
    inputs -- ``elapsed_s``, ``steps``, ``launch_mode`` -- are all in the record.
    """
    if not isinstance(smoke, dict):
        return smoke
    hint = smoke.get("cost_projection_hint")
    if not isinstance(hint, dict) or not hint.get("elapsed_s") or not hint.get("steps"):
        return smoke
    refreshed = dict(smoke)
    refreshed["cost_projection_hint"] = project_frozen_run_cost(
        {"elapsed_s": hint["elapsed_s"], "steps": hint["steps"],
         "launch_mode": smoke.get("launch_mode")})
    return refreshed


def stage3_running() -> bool:
    """Whether a Stage 3 run is alive.

    Stage 3 is the frozen four-card DDP run, so a Stage 2 candidate must not
    start beside it: both would take the whole host.
    """
    for path in sorted(STATE_DIR.glob("stage3__*.json")):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pid = state.get("pid") or state.get("worker_pid")
        if not pid:
            continue
        try:
            os.kill(int(pid), 0)
        except (OSError, ProcessLookupError, ValueError, TypeError):
            continue
        return True
    return False


def declared_epochs(tree) -> int | None:
    """The explicit formal Stage2 budget a tree declares, or None.

    The locked ``config/train_config.json`` may carry a diagnostic budget (for
    example 80 epochs).  An issue that authorises the formal 1000-epoch rerun
    says so in a separate ``config/formal_epochs.json``; config bytes and
    mechanism constants stay frozen, and the run-time budget is raised only
    through this declaration.  A value below the frozen budget is ignored.
    """
    try:
        payload = json.loads((Path(tree) / "config" / "formal_epochs.json").read_text())
        value = int(payload.get("epochs"))
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return value if value >= STAGE2_FROZEN_EPOCHS else None


def _stage2_finished(result_dir: Path, tree: Path = None) -> bool:
    """Whether the Stage 2 run of this arm reached its last epoch.

    The trainer writes one row per epoch, so the last epoch is the proof that
    the run completed; the exported SID on its own says nothing. The metrics
    live where the trainer's own LOG_DIR points -- under the tree for the trees
    that follow the baseline convention, under the result directory for the
    others -- so both places are read.
    """
    candidates = [Path(result_dir) / "logs" / "training_metrics.jsonl"]
    if tree is not None and declared_post_hoc_entry(tree):
        # A declared post-hoc tree fits once and records train_end; it never
        # writes the frozen 1000 train rows, so that proof cannot apply.
        metrics = candidates[0]
        if not metrics.is_file():
            return False
        if _last_record(metrics, "train_end") is None:
            return False
        return all((Path(result_dir) / name).is_file()
                   for name in STAGE2_REQUIRED_ARTIFACTS)
    if tree is not None:
        try:
            candidates.append(Path(tree_log_paths(Path(tree))["metrics"]))
        except (KeyError, OSError):
            pass
    metrics = next((path for path in candidates if path.is_file()), None)
    if metrics is None:
        return False
    last_epoch = 0
    try:
        for line in metrics.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "train" and row.get("epoch"):
                last_epoch = max(last_epoch, int(row["epoch"]))
    except OSError:
        return False
    target = declared_epochs(tree) if tree is not None else None
    return last_epoch >= (target if target is not None else STAGE2_FROZEN_EPOCHS)


def _stop_stage2_job(job: dict) -> None:
    """Stop a running Stage 2 job whose measured cost is out of budget."""
    tree = job.get("stage2_tree") or job.get("tree")
    if not tree:
        return
    key = "stage2__" + Path(tree).name
    state = load_state(key)
    pid = state.get("worker_pid") or state.get("pid")
    if pid:
        for signal_number in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(int(pid)), signal_number)
            except (OSError, ProcessLookupError, ValueError):
                break
    save_state(key, {**state, "status": "resource_blocked",
                     "stopped_at": time.time()})


def project_from_training_metrics(result_dir: Path) -> dict:
    """Project the frozen run from the epochs the candidate has already run.

    The trainer writes one row per epoch, so the measured epoch time is the
    real cost of the real data. A projection over the budget is a resource
    fact about this host, not a statement about the mechanism.
    """
    metrics = Path(result_dir) / "logs" / "training_metrics.jsonl"
    if not metrics.is_file():
        return {"projected_hours": None, "reason": "no metrics yet"}
    rows = []
    try:
        for line in metrics.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "train" and row.get("epoch"):
                rows.append(row)
    except OSError:
        return {"projected_hours": None, "reason": "the metrics file is unreadable"}
    if len(rows) < 2:
        return {"projected_hours": None, "reason": "not enough epochs measured yet"}
    first, last = rows[0], rows[-1]
    epochs = float(last["epoch"]) - float(first["epoch"])
    seconds = float(last.get("wall_time_s", 0)) - float(first.get("wall_time_s", 0))
    if epochs <= 0 or seconds <= 0:
        return {"projected_hours": None, "reason": "the epoch timing is unusable"}
    per_epoch = seconds / epochs
    return {"projected_hours": per_epoch * STAGE2_FROZEN_EPOCHS / 3600.0,
            "per_epoch_s": per_epoch, "measured_epochs": int(epochs),
            "epochs": STAGE2_FROZEN_EPOCHS, "budget_hours": STAGE2_COST_BUDGET_HOURS}



def free_stage2_port(start: int = None, span: int = 200) -> int:
    """A rendezvous port that is free right now.

    The contract fixes 50202 as the port of the four-rank Stage 2 job, which is
    correct while one job runs. Stage 2 may now run several candidates at once,
    and a second job that asks for the same port dies with 'address already in
    use' -- silently, because the failure happens inside torchrun. The first free
    port from the contract's own upward keeps the frozen default for the first
    job and gives every concurrent job its own.
    """
    import socket
    base = int(start if start is not None else STAGE2_PORT_CONTRACT)
    for offset in range(int(span)):
        candidate = base + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                continue
        return candidate
    raise RuntimeError("no free Stage 2 rendezvous port in [%d, %d)" % (base, base + span))


def _single_card_capable_text(text: str) -> bool:
    """Declared marker, or a launcher that never forks torchrun."""
    if SINGLE_GPU_MARKER.search(text):
        return True
    marker = "def _launch_via_torchrun"
    if marker not in text:
        return False
    body = text.split(marker, 1)[1]
    for stop in ("\ndef ", "\nif __name__"):
        cut = body.find(stop)
        if cut >= 0:
            body = body[:cut]
    return "torchrun" not in body and "subprocess" not in body


def stage2_supports_single_gpu(entry: Path | None) -> bool:
    """Whether this tree's trainer declares the single-card launch contract."""
    if entry is None:
        return False
    try:
        return _single_card_capable_text(entry.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return False


def stage2_launch_decision(gpu_probe: dict, *, single_card_ok: bool = False) -> str | None:
    """Refuse a layout the trainer cannot honour.

    The frozen four-card recipe stays the default.  A one-card host is accepted
    only when the trainer declares the single-card contract (the owner
    authorised this regime); the trainer then keeps the Stage2 global batch at
    4096 in one process.
    """
    mode = gpu_probe.get("mode")
    visible = int(gpu_probe.get("visible_count") or 0)
    if mode == "ddp" and visible >= 4:
        return None
    if mode == "single-gpu" and single_card_ok:
        return None
    if mode == "single-gpu":
        return ("one visible CUDA card and the trainer does not declare the single-card "
                "launch contract; add SINGLE_GPU_ENV or run on four cards")
    return "formal Stage2 requires four visible CUDA cards and the frozen ddp4 recipe"


def stage3_supports_single_gpu() -> bool:
    """Whether the Stage3 trainer honours the single-card launch contract.

    Stage3 has one shared trainer instead of per-tree copies, so the capability is
    a property of that one file: the same marker the Stage2 trees carry, so a
    trainer that loses the branch is refused rather than promised a single card.
    """
    entry = STAGE3_DIR / "train_HG-Rec.py"
    if not entry.is_file():
        return False
    try:
        return bool(
            SINGLE_GPU_MARKER.search(
                entry.read_text(encoding="utf-8", errors="replace")
            )
        )
    except OSError:
        return False


def stage3_launch_decision(gpu_probe: dict) -> str | None:
    """``None`` -> dispatch, otherwise why Stage3 must not start on this layout.

    Both layouts are the trainer's own business: the fixed 4-rank fork when the
    host offers 4 cards, and the single-card branch (same trainer, no torchrun,
    smaller infer batch) when it does not. Only a host with no card at all, or a
    trainer that has lost the single-card contract, is refused.
    """
    mode = gpu_probe.get("mode")
    if mode == "none":
        return (
            "no CUDA device is visible to this server "
            f"(CUDA_VISIBLE_DEVICES={gpu_probe.get('cuda_visible_devices')!r}, "
            f"physical={gpu_probe.get('physical')}); both the 4-rank and the "
            "single-card layouts need at least one card"
        )
    if mode == "single-gpu" and not gpu_probe.get("entrypoint_supports_single_gpu"):
        return (
            f"{gpu_probe.get('visible_count')} CUDA device(s) visible, but the Stage3 "
            "trainer has no single-card launch path (it forks 4-rank torchrun); run it "
            "on a 4-card allocation, or add the single-card contract to the trainer first"
        )
    return None


def stage3_child_env(cwd: Path, layout: dict) -> dict:
    """Child environment: ``logical_env`` plus the layout this host was probed as.

    The trainer reads ``GENREC_SINGLE_GPU`` to skip the 4-rank fork. The device
    list is left exactly as the caller set it, so an operator who pinned one
    specific card is not overridden.
    """
    env = logical_env(cwd)
    env["GENREC_STAGE3_MODE"] = str(layout.get("mode") or "none")
    # A Stage-3 run has to be reproducible: the same arm, the same seed and the
    # same code must give the same test number. torch.use_deterministic_algorithms
    # is on in the trainer, but a cuBLAS GEMM is not deterministic on CUDA
    # without this workspace configuration, and torch says so in a warning on
    # every run. Measured consequence: two runs of the frozen baseline, the same
    # code and the same seed, ended at test_R@10 0.0555 and 0.0402 -- a spread
    # of 38% relative, larger than every difference the mechanism campaigns have
    # been reporting.
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if layout.get("mode") == "single-gpu":
        env["GENREC_SINGLE_GPU"] = "1"
    else:
        # A trainer tests this variable for truthiness, and "0" is truthy.
        env.pop("GENREC_SINGLE_GPU", None)
    return env


# --------------------------------------------------------------------------
# Stage2 tree resolution: which tree to run is a parameter, not a constant
# --------------------------------------------------------------------------


def declared_post_hoc_entry(tree_path):
    """Lazy bridge used by _stage2_finished before the Stage2 service is imported."""
    from tools.stage2_runtime.service import declared_post_hoc_entry as _impl
    return _impl(tree_path)


def tree_log_paths(tree):
    """Lazy bridge to the Stage2 identity helper used by _stage2_finished."""
    from tools.stage2_identity import tree_log_paths as _impl
    return _impl(tree)


def _last_record(*args, **kwargs):
    from tools.stage2_runtime.service import _last_record as _impl
    return _impl(*args, **kwargs)
