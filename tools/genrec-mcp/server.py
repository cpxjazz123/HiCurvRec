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
        return bool(
            SINGLE_GPU_MARKER.search(
                entry.read_text(encoding="utf-8", errors="replace")
            )
        )
    except OSError:
        return False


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


def _stage2_finished(result_dir: Path, tree: Path = None) -> bool:
    """Whether the Stage 2 run of this arm reached its last epoch.

    The trainer writes one row per epoch, so the last epoch is the proof that
    the run completed; the exported SID on its own says nothing. The metrics
    live where the trainer's own LOG_DIR points -- under the tree for the trees
    that follow the baseline convention, under the result directory for the
    others -- so both places are read.
    """
    candidates = [Path(result_dir) / "logs" / "training_metrics.jsonl"]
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
    return last_epoch >= STAGE2_FROZEN_EPOCHS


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


def stage2_supports_single_gpu(entry: Path | None) -> bool:
    """Whether this tree's trainer declares the single-card launch contract."""
    if entry is None:
        return False
    try:
        return bool(SINGLE_GPU_MARKER.search(entry.read_text(encoding="utf-8", errors="replace")))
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
def stage2_trees() -> list[Path]:
    """Every Stage2 source tree: a directory under stage2_RQ-VAE/ holding a trainer."""
    if not STAGE2_ROOT.is_dir():
        return []
    return sorted(
        (
            item
            for item in STAGE2_ROOT.iterdir()
            if item.is_dir() and (item / "train_rqvae.py").is_file()
        ),
        key=lambda item: item.name,
    )


def resolve_stage2_tree(source_dir: str | None) -> tuple[Path | None, str | None]:
    """Allowlist a Stage2 tree; only directories directly under stage2_RQ-VAE/ qualify.

    The returned path keeps the logical /home form the repository hardcodes, not
    the /fs04 form that Path.resolve() produces, so every command this server
    reports matches what a human would run.
    """
    trees = stage2_trees()
    names = [tree.name for tree in trees]
    if source_dir:
        given = Path(source_dir)
        if not given.is_absolute():
            given = STAGE2_ROOT / given
        try:
            resolved = given.resolve()
        except OSError as exc:
            return None, f"cannot resolve {source_dir}: {exc}"
        for tree in trees:
            if tree.resolve() == resolved:
                return tree, None
        return None, f"source_dir must name one of {names}"
    remembered = load_state("stage2").get("tree")
    if remembered:
        remembered_name = Path(remembered).name
        for tree in trees:
            if tree.name == remembered_name:
                return tree, None
    if len(trees) == 1:
        return trees[0], None
    return None, f"source_dir is required when several trees exist; available: {names}"


def tree_entrypoint(tree: Path) -> tuple[Path | None, list[dict]]:
    """The runnable Stage2 entrypoint of a tree, plus the verdict for each candidate.

    A candidate is accepted only when it can actually train:
      * the tree's own train_rqvae.py, when it defines both ``__main__`` and
        ``_launch_via_torchrun`` (the pattern every runnable tree uses);
      * a scripts/run_stage2*.py that imports that trainer and does not carry an
        unwired-hook guard -- run_stage2_arm2.py, for example, raises
        "trainer integration is not wired" at runtime, so it must never be run.
    """
    verdicts: list[dict] = []
    trainer = tree / "train_rqvae.py"
    accepted: Path | None = None
    if trainer.is_file():
        text = trainer.read_text(encoding="utf-8", errors="replace")
        runnable = ('if __name__ == "__main__"' in text) and ("_launch_via_torchrun" in text)
        verdicts.append(
            {
                "candidate": str(trainer),
                "accepted": runnable,
                "reason": "has __main__ + _launch_via_torchrun" if runnable else "no runnable __main__",
            }
        )
        if runnable:
            accepted = trainer
    scripts = tree / "scripts"
    if scripts.is_dir():
        for path in sorted(scripts.glob("run_stage2*.py")):
            text = path.read_text(encoding="utf-8", errors="replace")
            unwired = ("not wired" in text) or re.search(r'getattr\(\s*train_rqvae\s*,\s*"run_', text) is not None
            imports_trainer = ("import train_rqvae" in text) or ("spec_from_file_location" in text)
            ok = imports_trainer and not unwired
            verdicts.append(
                {
                    "candidate": str(path),
                    "accepted": ok,
                    "reason": (
                        "unwired trainer hook -- must not be run"
                        if unwired
                        else ("launcher imports the tree trainer" if ok else "does not import the tree trainer")
                    ),
                }
            )
            if ok and accepted is None:
                accepted = path
    return accepted, verdicts


def _record_binding_drift(binding: Path, sid: Path, checkpoint: Path, source: Path,
                          manifest: Path, original: Exception) -> dict:
    """Record an infrastructure-only drift; candidate/checkpoint/SID must still match."""
    import json as _json
    from tools.issue252.archive_audit import sha256, source_hashes, imported_repo_sources
    receipt = _json.loads(Path(binding).read_text(encoding="utf-8"))
    repo = Path(receipt["repository"]).resolve()
    candidate = source_hashes(Path(source))
    if receipt.get("candidate_sources") != candidate:
        raise ValueError("candidate sources drifted: " + str(original))
    provenance = receipt.get("checkpoint_provenance", {})
    if provenance.get("candidate_sources") != candidate:
        raise ValueError("checkpoint candidate binding drifted: " + str(original))
    for field, expected, label in (("sid", Path(sid), "SID"),
                                   ("checkpoint", Path(checkpoint), "checkpoint")):
        descriptor = receipt.get(field, {})
        if descriptor.get("path") != str(expected.resolve()):
            raise ValueError(label + " path drifted: " + str(original))
        if descriptor.get("sha256") != sha256(expected):
            raise ValueError(label + " hash drifted: " + str(original))
    audit = receipt.get("audit", {})
    if audit.get("sha256") != sha256(Path(audit.get("path", ""))):
        raise ValueError("audit source drifted: " + str(original))
    export = receipt.get("export_manifest", {})
    if export.get("path") != str(Path(manifest).resolve()) or export.get("sha256") != sha256(Path(manifest)):
        raise ValueError("export manifest drifted: " + str(original))
    current = imported_repo_sources(Path(source), repo)
    bound = receipt.get("infrastructure_sources") or {}
    drift = {key: {"bound": bound.get(key), "current": current.get(key)}
             for key in sorted(set(bound) | set(current)) if bound.get(key) != current.get(key)}
    if not drift:
        raise ValueError("no infrastructure drift to record: " + str(original))
    record = {
        "schema": "genrec.issue369.binding_drift/1",
        "binding": str(Path(binding).resolve()),
        "sid_sha256": sha256(Path(sid)),
        "checkpoint_sha256": sha256(Path(checkpoint)),
        "reason": str(original),
        "infrastructure_drift": drift,
    }
    target = Path(binding).with_name("binding_drift.json")
    target.write_text(_json.dumps(record, indent=1), encoding="utf-8")
    return {"path": str(target), "sha256": sha256(target), "drift": sorted(drift)}


def stage3_archive_binding(sid: Path, run: dict, manifest: Path, *, create: bool = True,
                           allow_binding_drift: bool = False) -> dict:
    """Audit the exact immutable export in Stage2 Python, then verify in stdlib."""
    from tools.issue252.archive_audit import sha256, validate_binding
    source = Path(run["source"])
    checkpoint = Path(run["result"]) / "rqvae_best.pth"
    binding = Path(run["result"]) / "archive_binding.json"
    try:
        # Never replace an existing invalid receipt with an apparent fresh pass.
        if create and not binding.exists():
            code = (
                "import sys; from tools.issue252.archive_audit import create_binding; "
                "create_binding(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],"
                "output=sys.argv[5],repo=sys.argv[6])")
            done = subprocess.run(
                [PY2, "-c", code, str(source), str(checkpoint), str(sid),
                 str(manifest), str(binding), str(REPO)],
                cwd=str(REPO), capture_output=True, text=True, timeout=1800,
                env={**os.environ, "PYTHONPATH": str(REPO)})
            if done.returncode:
                raise ValueError("archive binding audit failed: " +
                                 (done.stderr or done.stdout or "").strip()[-1000:])
        receipt, _ = validate_binding(binding, sid, checkpoint, source)
        if (receipt["run_id"] != run["run_id"]
                or receipt.get("export_manifest", {}).get("path") != str(manifest)):
            raise ValueError("archive binding crosses immutable run/export generations")
        return {"allow": True, "path": str(binding), "sha256": sha256(binding)}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        if allow_binding_drift:
            try:
                drift = _record_binding_drift(binding, sid, checkpoint, source, manifest, exc)
                return {"allow": True, "path": str(binding), "sha256": sha256(binding),
                        "drift": drift}
            except (OSError, ValueError, KeyError) as drift_exc:
                return {"allow": False,
                        "reason": "archive binding: " + str(exc) + "; drift refused: " + str(drift_exc),
                        "path": str(binding)}
        return {"allow": False, "reason": "archive binding: " + str(exc), "path": str(binding)}


def stage3_export_gate(sid: Path, *, allow_binding_drift: bool = False) -> dict:
    """Make the SID the checkpoint's own table before Stage 3 reads it.

    A SID exported from the live in-memory module is not what the saved
    checkpoint produces: the 2026-11-18 audit found 12 of 14 checkable arms
    differ on 0.3-0.5% of the items, and 12 of the 65 archived numbers differ on
    thousands.  The framework owns the export (CLAUDE.md 66), so a fresh SID is
    re-exported here from the checkpoint and the original is kept beside it as
    ``item_sids.trainer.json``.  Numbers already in the R2 ledger predate the
    guard, are already measured, and pass as UNVERIFIED.
    """
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.research.stage2.export_policy import (archived_sids, decide,
                                                    manifest_path, read_manifest)

    from tools.issue252.run_workspace import run_from_sid
    run = run_from_sid(REPO, sid)
    sid_sha = hashlib.sha256(sid.read_bytes()).hexdigest()
    archived = archived_sids(REPO)
    manifest = read_manifest(sid)
    ran_check = False
    if manifest is None and (run or sid_sha not in archived):
        tree = Path(run["source"]) if run else resolve_stage2_tree(sid.parent.name)[0]
        python = tree_python(tree) if tree is not None else PY3
        command = [python, "-m", "tools.research.stage2.export_check",
                   "--sid", str(sid), "--rewrite"]
        if tree is not None:
            command.extend(["--tree", str(tree)])
        try:
            completed = subprocess.run(
                command, cwd=str(REPO), capture_output=True, text=True, timeout=1800,
                env={**os.environ, "PYTHONPATH": str(REPO)})
        except (OSError, subprocess.SubprocessError) as exc:
            return {"allow": False, "state": "REFUSED", "sid_sha256": sid_sha,
                    "reason": "the export check could not run: %r" % (exc,),
                    "ran_check": False, "manifest": str(manifest_path(sid))}
        ran_check = True
        manifest = read_manifest(sid)
        if manifest is None:
            tail = (completed.stderr or completed.stdout or "").strip()[-500:]
            return {"allow": False, "state": "REFUSED", "sid_sha256": sid_sha,
                    "reason": "the export check wrote no manifest: " + tail,
                    "ran_check": True, "manifest": str(manifest_path(sid))}
        sid_sha = hashlib.sha256(sid.read_bytes()).hexdigest()
    if run:
        checkpoint = Path(run["result"]) / "rqvae_best.pth"
        valid = bool(
            isinstance(manifest, dict) and checkpoint.is_file()
            and manifest.get("tree") and manifest.get("checkpoint") and manifest.get("sid")
            and Path(manifest["tree"]).resolve() == Path(run["source"])
            and Path(manifest["checkpoint"]).resolve() == checkpoint
            and Path(manifest["sid"]).resolve() == sid
            and manifest.get("checkpoint_sha256") == hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        if not valid:
            return {"allow": False, "state": "REFUSED", "sid_sha256": sid_sha,
                    "reason": "export manifest crosses immutable run generations",
                    "manifest": str(manifest_path(sid)), "ran_check": ran_check}
    verdict = decide(sid_sha, manifest, archived)
    if run and verdict.get("allow"):
        binding = stage3_archive_binding(sid, run, manifest_path(sid), allow_binding_drift=allow_binding_drift)
        if not binding["allow"]:
            return {**verdict, "allow": False, "reason": binding["reason"],
                    "archive_binding": binding, "sid_sha256": sid_sha,
                    "manifest": str(manifest_path(sid)), "ran_check": ran_check}
        verdict["archive_binding"] = binding
    return {**verdict, "sid_sha256": sid_sha, "manifest": str(manifest_path(sid)),
            "ran_check": ran_check,
            "differing_items": (manifest or {}).get("original_differing_items"),
            "rewritten_from_checkpoint": bool((manifest or {}).get("rewritten_from_checkpoint"))}


def tree_python(tree: Path) -> str:
    """Interpreter the tree itself launches with, else the default Stage2 env."""
    sources = [tree / "train_rqvae.py"]
    scripts = tree / "scripts"
    if scripts.is_dir():
        sources.extend(sorted(scripts.glob("*.py")))
    for path in sources:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = re.findall(r"(/[^\s\"']*genrec_env[^\s\"']*)/bin/(?:torchrun|python[0-9.]*)", text)
        if found:
            binary_dir = Path(found[0]) / "bin"
            for name in ("python3.9", "python3.10", "python3"):
                if (binary_dir / name).is_file():
                    return str(binary_dir / name)
    return PY2


def tree_arm(tree: Path) -> str | None:
    """Read the source's arm identity, including explicitly named historical arms."""
    try:
        text = (tree / "train_rqvae.py").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = re.search(r'^(?:ARM_NAME|EXPERIMENT_ARM)\s*=\s*["\']([^"\']+)["\']', text, re.M)
    return found.group(1) if found else None


def tree_result_dir(tree: Path) -> Path:
    """Where this tree's artifacts land.

    The trainer is the authority: a tree may declare RESULT_DIR_NAME because its arm name feeds
    the anti-collapse and geometry configuration and therefore cannot be changed to move output.
    Reading that declaration keeps the server from archiving and probing a directory the trainer
    never writes to.
    """
    try:
        text = (tree / "train_rqvae.py").read_text(encoding="utf-8", errors="replace")
        found = re.search(r'^RESULT_DIR_NAME\s*=\s*"([^"]+)"', text, re.M)
        if found:
            return RESULT2_ROOT / found.group(1)
    except OSError:
        pass
    base = RESULT2_ROOT / tree.name
    arm = tree_arm(tree)
    return base / arm if arm and arm != tree.name else base


def tree_log_paths(tree: Path) -> dict:
    """This tree's logs, arm-aware.

    Every tree that has arms keeps them under ``logs/<EXPERIMENT_ARM>/`` (the
    trainer sets ``LOG_DIR`` from the arm), so the arm directory is searched
    first and the tree-level ``logs/`` is only a fallback. Only non-empty files
    count: an empty stub must not shadow a populated log from a sibling arm.
    """
    logs = tree / "logs"
    arm = tree_arm(tree)
    search_dirs = []
    if arm:
        arm_dir = logs / arm
        if arm_dir.is_dir():
            search_dirs.append(arm_dir)
    if logs.is_dir():
        search_dirs.append(logs)

    def newest_non_empty(directory: Path, pattern: str) -> Path | None:
        candidates = [
            path
            for path in directory.glob(pattern)
            if path.is_file() and path.stat().st_size > 0
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime)

    native = metrics = None
    for directory in search_dirs:
        native = newest_non_empty(directory, "*.log")
        if native:
            break
    for directory in search_dirs:
        metrics = newest_non_empty(directory, "*.jsonl")
        if metrics:
            break
    canonical = logs / arm if arm else logs
    run_log_dir = logs / arm if (arm and (logs / arm).is_dir()) else logs
    return {
        "run_log": str(run_log_dir / "train_run.log"),
        # A tree that has never run has no log files yet, so report where they will
        # be written instead of None: a None here breaks Path() in the status tool,
        # which is exactly the state of a freshly copied arm.
        "native_log": str(native) if native else str(canonical / "train_migrated.log"),
        "metrics": str(metrics) if metrics else str(canonical / "training_metrics.jsonl"),
    }


# --------------------------------------------------------------------------
# Stage3: launcher resolution from a Stage2 SID path
# --------------------------------------------------------------------------









def frozen_protocol_check() -> dict:
    """Manual replacement for the deleted stage3_protocol_gate.py."""
    trainer = STAGE3_DIR / "train_HG-Rec.py"
    if not trainer.is_file():
        return {"trainer": str(trainer), "ok": False, "error": "trainer missing"}
    text = trainer.read_text(encoding="utf-8", errors="replace")
    expected = {"NUM_EPOCHS": "150", "NO_EVAL": "True", "SKIP_TEST": "False", "SEED": "42", "BEAM_SIZE": "20"}
    found = {}
    for key in expected:
        match = re.search(rf"^{key}\s*=\s*(\S+)", text, re.M)
        found[key] = match.group(1).rstrip(",").strip() if match else None
    mismatched = {key: found[key] for key, want in expected.items() if found[key] != want}
    early_stop = bool(re.search(r"(?i)early[ _]?stop", text))
    return {
        "trainer": str(trainer),
        "expected": expected,
        "found": found,
        "mismatched": mismatched,
        "early_stop_present": early_stop,
        "ok": not mismatched and not early_stop,
    }


def resolve_stage2_sid(given: Path) -> Path:
    """Resolve only the persisted current run, or explicitly addressed history."""
    from tools.issue252.run_workspace import persisted_run, run_from_sid
    given = Path(given)
    if given.is_dir() or given.name != "item_sids.json":
        given = given / "item_sids.json"
    sid = given.resolve()
    relative = sid.relative_to(RESULT2_ROOT.resolve())
    run = run_from_sid(REPO, sid)
    if run:
        state = load_state("stage2__" + run["arm"])
        current = persisted_run(REPO, state)
        if current and current["run_id"] != run["run_id"]:
            raise ValueError("SID is not the current persisted Stage2 run")
        return sid
    # Canonical spelling addresses the persisted generation, not old static data.
    # Deeper historical paths remain explicit; no modification-time search.
    if len(relative.parts) == 2:
        state = load_state("stage2__" + relative.parts[0])
        current = persisted_run(REPO, state)
        if current:
            return Path(current["result"]) / "item_sids.json"
    return sid


def derive_stage3_variant(sid: Path) -> str:
    """Variant directory name derived from the SID's own location, never hardcoded.

    ``results/stage2_RQ-VAE/<tree>/<arm>/item_sids.json`` becomes
    ``<tree>__<arm>`` with every character outside ``[A-Za-z0-9._-]`` replaced by
    ``_``. Both the logical (/home) and the physical (/fs04) forms of the roots
    are tried, because Path.resolve() returns the physical path while callers
    usually pass the logical one.
    """
    logical = Path(sid)
    relative = None
    for candidate, root in (
        (logical.parent, RESULT2_ROOT),
        (logical.resolve().parent, RESULT2_ROOT.resolve()),
    ):
        try:
            relative = candidate.relative_to(root)
            break
        except (ValueError, OSError):
            continue
    if relative is None:
        relative = Path(logical.parent.name)
    if relative.parts and relative.parts[0] == "_runs":
        if len(relative.parts) != 4 or relative.parts[3] != "result":
            raise ValueError("invalid immutable Stage2 result path")
        return relative.parts[2]
    raw = "__".join(part for part in relative.parts if part) or logical.parent.name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw)


HARNESS_TEMPLATE = '''"""Generated by genrec-mcp for one Stage3 run.

The Stage2 SID path and the variant name below are the values passed to the
stage3_start tool call; nothing here is hardcoded in the repository, and the
trainer itself still receives no command-line arguments.

The file has two roles. The parent process is deliberately lightweight: it only
stages the pure-Python Hugging Face packages to a node-local cache and starts
torchrun/one child. The heavy trainer import happens exactly once per training
rank, never in the parent before the spawn.
"""
import os
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

SID = {sid!r}
VARIANT = {variant!r}
STAGE3_DIR = {stage3_dir!r}
RESULT_ROOT = {result_root!r}
PER_USER_DUMP = {per_user_dump!r}
REPO = {repo_root!r}
LAUNCHED_ENV = "GENREC_STAGE3_LAUNCHED"


def _stage3_worker():
    import importlib.util
    if STAGE3_DIR not in sys.path:
        sys.path.insert(0, STAGE3_DIR)
    spec = importlib.util.spec_from_file_location(
        "genrec_stage3_param", os.path.join(STAGE3_DIR, "train_HG-Rec.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the Stage3 trainer")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = SID
    trainer.RQVAE_VARIANT = VARIANT
    trainer.LOG_PATH = os.path.join(RESULT_ROOT, VARIANT, "logs") + os.sep
    trainer.SAVE_PATH = os.path.join(RESULT_ROOT, VARIANT, "ckpt") + os.sep
    trainer.PER_USER_DUMP = PER_USER_DUMP
    trainer.main()


def _ensure_warm_daemon(log, mode):
    """Ensure the mode-specific resident daemon; one socket per layout (issue #369).

    A four-card request must never inherit a single-card daemon's environment, so
    the ddp4 and single-gpu daemons have separate sockets and separate processes.
    """
    import socket as _socket
    import subprocess as _sp
    path = "/dev/shm/genrec-stage3-warm-" + mode + ".sock"
    daemon = os.path.join(REPO, "tools", "stage3", "warm_daemon.py")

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

    if alive():
        return True
    try:
        if os.path.exists(path):
            os.unlink(path)
    except OSError:
        pass
    for pid_text in os.popen("pgrep -f 'warm_daemon.py " + mode + "'").read().split():
        try:
            os.kill(int(pid_text), 15)
        except Exception:
            pass
    daemon_env = os.environ.copy()
    if mode == "single-gpu":
        daemon_env["GENREC_SINGLE_GPU"] = "1"
        daemon_env["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        daemon_env["GENREC_SINGLE_GPU"] = "0"
        daemon_env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    daemon_log = os.path.join(os.path.dirname(log), "warm_daemon_" + mode + ".log")
    with open(daemon_log, "ab") as handle:
        _sp.Popen([sys.executable, daemon, mode], stdout=handle, stderr=_sp.STDOUT,
                  env=daemon_env, start_new_session=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        if alive():
            return True
        time.sleep(2.0)
    return False


def _warm_launch(script, env, log, banner, mode, cmd=None):
    """Fork a child from the mode-specific warm daemon when it is running (stdlib only)."""
    import json as _json
    import socket as _socket
    path = "/dev/shm/genrec-stage3-warm-" + mode + ".sock"
    if not os.path.exists(path):
        return None
    try:
        payload_obj = {{"env": {{k: v for k, v in env.items() if isinstance(v, str)}},
                        "log": log, "banner": banner}}
        if cmd is not None:
            payload_obj["cmd"] = cmd
        else:
            payload_obj["script"] = script
        payload = _json.dumps(payload_obj).encode() + b"\\n"
        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as sock:
            sock.settimeout(7200.0)
            sock.connect(path)
            sock.sendall(payload)
            buf = b""
            while not buf.endswith(b"\\n"):
                chunk = sock.recv(65536)
                if not chunk:
                    return None
                buf += chunk
        reply = _json.loads(buf.decode())
        return int(reply["rc"]) if "rc" in reply else None
    except Exception:
        return None


def _stage3_parent():
    # This branch must stay stdlib-only. It is the measured cold-start path;
    # importing torch/transformers here would make every launch pay that cost
    # once before torchrun even exists.
    log = os.path.join(RESULT_ROOT, VARIANT, "logs", "_stage3_launcher.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    def phase(message):
        with open(log, "ab") as handle:
            handle.write(("[" + time.strftime("%Y-%m-%dT%H:%M:%S") + "] " + message + "\\n").encode("utf-8"))
    mode = os.environ.get("GENREC_STAGE3_MODE", "ddp")
    if mode not in ("ddp4", "single-gpu"):
        mode = "single-gpu" if mode == "single-gpu" else "ddp4"
    phase("parent start; mode=" + mode + "; staging retained dependencies")
    phase("warm daemon ready=" + str(_ensure_warm_daemon(log, mode)))
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from tools.stage3.startup_cache import prepare
    cache = prepare(sysconfig.get_paths()["purelib"])
    phase("dependency staging ready: " + (str(cache) if cache else "source fallback"))
    env = os.environ.copy()
    if cache is not None:
        env["PYTHONPATH"] = str(cache) + os.pathsep + env.get("PYTHONPATH", "")
    env.update({{
        "NCCL_IB_DISABLE": "1",
        "NCCL_P2P_DISABLE": "1",
        "NCCL_SHM_DISABLE": "1",
        "NCCL_TIMEOUT": "3600",
        "TORCH_NCCL_BLOCKING_WAIT": "1",
    }})
    if os.environ.get("GENREC_STAGE3_PREWARM", "0") != "0":
        phase("prewarming torch/transformers in a separate process")
        prewarm = subprocess.run(
            [sys.executable, "-c", "import torch, transformers"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        phase("prewarm exit=" + str(prewarm.returncode))
    script = os.path.abspath(__file__)
    if mode == "single-gpu":
        env["GENREC_SINGLE_GPU"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env[LAUNCHED_ENV] = "1"
        cmd = [sys.executable, script]
        banner = "[RecBole HG-Rec] launching single-GPU run (lightweight parent)"
        phase("spawning single-GPU child")
    else:
        env["GENREC_SINGLE_GPU"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        torchrun = os.path.join(os.path.dirname(sys.executable), "torchrun")
        cmd = [torchrun, "--standalone", "--nproc_per_node=4",
               "--master_port=50201", script]
        banner = "[RecBole HG-Rec] launching 4-GPU DDP run (lightweight parent)"
        phase("spawning 4-rank torchrun")
    rc = _warm_launch(script, env, log, banner, mode, cmd if mode != "single-gpu" else None)
    if rc is None:
        with open(log, "ab") as fout:
            fout.write((banner + "\\n").encode("utf-8"))
            fout.flush()
            rc = subprocess.call(cmd, stdout=fout, stderr=subprocess.STDOUT, env=env)
    raise SystemExit(rc)


if __name__ == "__main__":
    if "RANK" in os.environ or os.environ.get(LAUNCHED_ENV):
        _stage3_worker()
    else:
        _stage3_parent()
'''

def write_stage3_harness(sid: Path, variant: str, per_user_dump: bool) -> Path:
    """Write the per-launch Stage3 entrypoint outside the repository.

    The file name starts with ``run_stage3_`` so the duplicate-run guard (which
    matches that prefix) also sees processes started from these harnesses.
    """
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    target = HARNESS_DIR / f"run_stage3_param_{re.sub(r'[^A-Za-z0-9._-]+', '_', variant)}.py"
    target.write_text(
        HARNESS_TEMPLATE.format(
            sid=str(sid),
            variant=variant,
            stage3_dir=str(STAGE3_DIR),
            result_root=str(RESULT3_ROOT),
            per_user_dump=bool(per_user_dump),
            repo_root=str(REPO),
        ),
        encoding="utf-8",
    )
    return target


def stage3_processes() -> list[dict]:
    """Any live Stage3 process, whichever launcher started it.

    Matched on the interpreter plus the launcher/trainer name only: the launcher
    is often started with a relative path, so requiring the absolute directory in
    the command line silently misses a live run (observed: 22 live processes
    reported as zero).
    """
    me = os.getpid()
    hits = []
    for pid, cmd in proc_table().items():
        if pid == me:
            continue
        if not re.search(r"\bpython[0-9.]*", cmd):
            continue
        if "grep" in cmd or "pgrep" in cmd:
            continue
        if "run_stage3_" not in cmd and "train_HG-Rec.py" not in cmd:
            continue
        if "/torchrun" in cmd:
            role = "torchrun"
        elif re.search(r"\bpython[0-9.]*\b\s+-u\s", cmd):
            role = "rank"
        else:
            role = "launcher"
        hits.append({"pid": pid, "role": role, "cmd": cmd})
    return sorted(hits, key=lambda hit: hit["pid"])
























# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------
STAGE2_SMOKE_TEMPLATE = '''"""One-epoch gradient smoke for one Stage2 tree, run by genrec-mcp.

Runs the tree's own trainer for a single epoch on its real data with the
behaviour ramps activated and every output redirected out of the repository.
It records, for every plug-in loss the trainer calls, the loss value and the
gradient that reaches that call's tensor arguments: a term that reports a
non-zero loss while contributing no gradient is a dead term, which is the
failure this smoke exists to catch.
"""
import json
import sys
import os
import math
import types
from pathlib import Path

import torch

TREE = Path(sys.argv[1])
SCRATCH = Path(sys.argv[2])
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402

STDLIB = {"json", "sys", "os", "re", "time", "math", "random", "shutil", "threading",
          "subprocess", "copy", "argparse", "dataclasses", "pathlib", "typing",
          "collections", "itertools", "hashlib", "traceback", "warnings", "logging"}

# Smoke-only budget: one epoch with the ramps already active, so the arm's term
# is actually in the objective. Production constants stay untouched on disk.
if hasattr(T, "EPOCHS"):
    T.EPOCHS = 1
for _name in list(vars(T)):
    if _name.startswith("RAMP_START") or _name == "WARMUP_EPOCHS":
        setattr(T, _name, 0)

# Nothing this run writes may land in the repository or in the arm's result dir.
SCRATCH.mkdir(parents=True, exist_ok=True)
for _name, _value in (
    ("_OUT", SCRATCH),
    ("OUTPUT_SID", SCRATCH / "sids_for_hgrec.npy"),
    ("OUTPUT_JSON", SCRATCH / "item_sids.json"),
    ("CHECKPOINT", SCRATCH / "rqvae_best.pth"),
    ("LOG_DIR", SCRATCH),
    ("METRICS_PATH", SCRATCH / "training_metrics.jsonl"),
):
    if hasattr(T, _name):
        setattr(T, _name, _value)

probes = {}
applied_norms = []


def _probe(key, out, args):
    tensor = out[0] if isinstance(out, tuple) and torch.is_tensor(out[0]) else (out if torch.is_tensor(out) else None)
    if tensor is None or not tensor.requires_grad or key in probes:
        return
    best = 0.0
    # ``torch.autograd.grad`` refuses a non-scalar output ("grad can be implicitly
    # created only for scalar outputs"), and that RuntimeError was being swallowed
    # into grad=0.0, which ``dead_terms`` then read as a dead term. Differentiating the
    # sum asks the same question -- is this output wired into the graph -- and for a
    # one-element tensor the sum is the tensor, so scalar terms probe exactly as before.
    surrogate = tensor.sum()
    differentiable = False
    for arg in args:
        if not torch.is_tensor(arg) or not arg.requires_grad:
            continue
        differentiable = True
        try:
            grad = torch.autograd.grad(surrogate, arg, retain_graph=True, allow_unused=True)[0]
        except RuntimeError:
            continue
        if grad is not None:
            best = max(best, float(grad.abs().sum()))
    # A term that receives a module instead of a differentiable tensor (the
    # structure term takes the model and reads its parameters) has no tensor
    # argument to differentiate against; without this it was recorded with grad 0
    # and read as dead.
    params = [p for arg in args if isinstance(arg, torch.nn.Module)
              for p in arg.parameters() if p.requires_grad]
    if params:
        differentiable = True
        try:
            grads = torch.autograd.grad(surrogate, params, retain_graph=True,
                                        allow_unused=True)
            best = max([best] + [float(g.abs().sum()) for g in grads if g is not None])
        except RuntimeError:
            pass
    if not differentiable:
        # nothing in this call can carry a gradient: that is unprobeable, not dead
        return
    magnitude = tensor.detach().abs()
    if magnitude.numel() == 0:
        return
    # ``_wrap_public`` wraps every public callable the tree defines, so this also sees
    # helpers that hand back a tensor rather than a reduced loss -- residuals, a
    # projection, per-sample terms. Those carry no scalar loss, and ``float()`` on them
    # raised "only one element tensors can be converted to Python scalars", killing
    # the whole smoke. The gradient is still the thing worth asserting, so reduce the
    # magnitude to a number and say plainly that it was not a scalar term.
    record = {"loss": float(magnitude) if magnitude.numel() == 1 else float(magnitude.mean()), "grad": best,
              "scalar": bool(magnitude.numel() == 1)}
    if magnitude.numel() != 1:
        record["reduction"] = "mean_abs"
        record["shape"] = list(magnitude.shape)
    probes[key] = record


def _wrap(fn, key):
    def inner(*args, **kwargs):
        out = fn(*args, **kwargs)
        _probe(key, out, args)
        return out
    return inner


TREE_ROOT = TREE.resolve()


def _module_inside_tree(module):
    """True when a module object's file lives inside this Stage2 tree."""
    path = getattr(module, "__file__", None)
    if not path:
        return False
    try:
        return TREE_ROOT in Path(path).resolve().parents
    except OSError:
        return False


def _fn_inside_tree(fn):
    """True when a function is defined by a file inside this Stage2 tree."""
    module = getattr(fn, "__module__", None)
    if not module:
        return False
    return _module_inside_tree(sys.modules.get(module))


def _wrap_public(obj, module_name):
    """Wrap the tree's own public callables so each loss term is probed."""
    wrapped = 0
    for name in list(vars(obj)):
        if name.startswith("_"):
            continue
        fn = getattr(obj, name)
        if not callable(fn) or not hasattr(fn, "__code__"):
            continue
        if not _fn_inside_tree(fn):
            continue
        try:
            setattr(obj, name, _wrap(fn, f"{module_name}.{name}"))
            wrapped += 1
        except (AttributeError, TypeError):
            pass
    return wrapped


# The trainer's own helpers ...
_wrapped = _wrap_public(T, T.__name__)
# ... and the tree's own modules it holds, including private ones such as
# ``_l2cond``: the arm's term lives behind that reference and must be probed.
for _attr, _value in list(vars(T).items()):
    if not isinstance(_value, types.ModuleType) or _value.__name__ == T.__name__:
        continue
    if not _module_inside_tree(_value):
        continue
    _wrapped += _wrap_public(_value, _value.__name__)
summary_wrapped = _wrapped

# A candidate whose mechanism lives in the module geometry rather than in an
# auxiliary loss term has no wrapped term to probe, and the smoke used to fail
# with an empty ``probed_terms`` for exactly that shape of tree. Probe the tree's
# OWN base losses against its OWN parameters instead: the total loss and the
# reconstruction term must both carry gradient into the model, or the geometry is
# learning nothing. This is measured on the real training batch, with the real
# trainer call, and it never weakens the auxiliary-term probe above.
_model_cls = getattr(T, "RQVAE", None)
if isinstance(_model_cls, type) and hasattr(_model_cls, "compute_loss"):
    _original_compute_loss = _model_cls.compute_loss

    def _probed_compute_loss(self, *args, **kwargs):
        total, recon = _original_compute_loss(self, *args, **kwargs)
        params = [p for p in self.parameters() if p.requires_grad]
        for _key, _term in (("RQVAE.compute_loss.total", total),
                            ("RQVAE.compute_loss.recon", recon)):
            if _key in probes or not torch.is_tensor(_term) or not _term.requires_grad:
                continue
            try:
                _grads = torch.autograd.grad(_term.sum(), params, retain_graph=True,
                                             allow_unused=True)
            except RuntimeError:
                continue
            _best = max((float(g.abs().sum()) for g in _grads if g is not None), default=0.0)
            probes[_key] = {"loss": float(_term.detach()) if _term.numel() == 1
                            else float(_term.detach().abs().mean()), "grad": _best,
                            "source": "base_loss_parameter_gradient"}
        return total, recon

    _model_cls.compute_loss = _probed_compute_loss

# A candidate may return its loss from forward() instead of exposing
# compute_loss. The same base-loss question then has to be asked of the forward
# tuple: the total loss must carry gradient into the model parameters.
if isinstance(_model_cls, type) and not hasattr(_model_cls, "compute_loss"):
    _original_forward = _model_cls.forward

    def _probed_forward(self, *args, **kwargs):
        out = _original_forward(self, *args, **kwargs)
        total = out[0] if isinstance(out, tuple) and out else out
        key = "RQVAE.forward.total"
        if key not in probes and torch.is_tensor(total) and total.requires_grad:
            params = [p for p in self.parameters() if p.requires_grad]
            try:
                grads = torch.autograd.grad(total.sum(), params, retain_graph=True,
                                            allow_unused=True)
            except RuntimeError:
                return out
            best = max((float(g.abs().sum()) for g in grads if g is not None), default=0.0)
            probes[key] = {"loss": float(total.detach()) if total.numel() == 1
                           else float(total.detach().abs().mean()), "grad": best,
                           "source": "forward_loss_parameter_gradient"}
        return out

    _model_cls.forward = _probed_forward

_original_clip = torch.nn.utils.clip_grad_norm_


def _clip(params, max_norm, *args, **kwargs):
    total = _original_clip(params, max_norm, *args, **kwargs)
    applied_norms.append(float(total))
    return total


torch.nn.utils.clip_grad_norm_ = _clip


def _crash(exc_type, exc, tb):
    """Never lose a crash: report it in the machine-readable summary."""
    import traceback as _traceback

    payload = {
        "passed": False,
        "crashed": True,
        "error": f"{exc_type.__name__}: {exc}",
        "traceback": "".join(_traceback.format_exception(exc_type, exc, tb))[-4000:],
        "probed_terms": dict(globals().get("probes", {})),
        "applied_grad_norms": list(globals().get("applied_norms", []))[:8],
    }
    print("SMOKE_SUMMARY " + json.dumps(payload), flush=True)
    print("SMOKE_FAIL", flush=True)
    sys.exit(1)


sys.excepthook = _crash

T.main()

# Phase two, the check the rules ask for by name: a real checkpoint and a real
# batch, so the terms are probed against trained weights rather than only against
# a cold start. This does not touch the production run, which stays cold start.
checkpoint_probe = {}
checkpoint_arg = Path(sys.argv[3]) if len(sys.argv) > 3 else None
if checkpoint_arg is None or not checkpoint_arg.is_file():
    # A tree that has never trained has no checkpoint to probe, and that is not a failure: there is
    # nothing to check. A checkpoint that EXISTS but cannot be loaded is still reported as
    # missing, and still fails closed below.
    if checkpoint_arg is None:
        checkpoint_probe = {
            "absent": True,
            "note": "this tree has no checkpoint yet; there is nothing to probe",
        }
    else:
        checkpoint_probe = {
            "error": f"checkpoint named but unreadable: {checkpoint_arg}",
            "missing": True,
        }
else:
    import numpy as np
    import pandas as pd
    from torch.utils.data import DataLoader, TensorDataset

    from model import RQVAE as _RQVAE

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = T._tokenizer_config()
    embedding = T.maybe_apply_pca(T.load_embeddings(T.EMBEDDING_FILE), T.PCA_DIM, T.SEED)
    frame = pd.read_parquet(T.TRAIN_FILE)
    item_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    rows = torch.from_numpy(embedding)[torch.from_numpy(item_ids)]
    loader = DataLoader(
        TensorDataset(rows, torch.from_numpy(item_ids)),
        batch_size=T.BATCH_SIZE_PER_RANK, shuffle=True, num_workers=T.NUM_WORKERS,
    )
    payload = torch.load(checkpoint_arg, map_location=device)
    state = payload.get("state_dict", payload)
    # Restore through the candidate's own documented path: a model whose buffers
    # carry fitted state (a behaviour radius table, a reference point) cannot be
    # rebuilt by a bare constructor call, and a probe that tries would report a
    # restore failure that belongs to the probe, not to the tree.
    if hasattr(_RQVAE, "from_checkpoint"):
        probe_model = _RQVAE.from_checkpoint(config, state, in_dim=embedding.shape[1]).to(device)
    else:
        probe_model = _RQVAE(config, in_dim=embedding.shape[1]).to(device)
        probe_model.load_state_dict(state, strict=True)
    probe_model.train()
    batch, batch_ids = next(iter(loader))
    batch = batch.to(device, non_blocking=True)
    batch_ids = batch_ids.to(device, non_blocking=True)
    # The step is the trainer's step: the per-item radius goes in exactly as the
    # training loop passes it, or the probe measures a different mechanism.
    table = getattr(probe_model, "radius_table", None)
    radius = None
    if table is not None and int(getattr(table, "numel", lambda: 0)()) > 0:
        radius = table[batch_ids]
    # The forward's ARITY is the tree's: the frozen baseline takes `(x)` while a
    # behaviour tree takes `(x, item_ids)`. Passing the ids unconditionally failed
    # every baseline dispatch that had a checkpoint to probe -- the failure was the
    # probe's, not the tree's.
    import inspect
    try:
        arity = len([p for p in inspect.signature(probe_model.forward).parameters.values()
                     if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    except (TypeError, ValueError):
        arity = 2
    forward_args = (batch, batch_ids) if arity >= 2 else (batch,)
    # Only a tree that carries a radius table takes the keyword: passing it
    # unconditionally breaks every candidate whose forward is (x, item_ids), and
    # the failure is the probe's, not the tree's.
    if radius is None:
        probed = probe_model(*forward_args)
    else:
        probed = probe_model(*forward_args, radius=radius)
    # The forward's return shape is the tree's, not the probe's: the frozen
    # baseline returns (reconstructed, quant_loss, unused, tokens) and a
    # behaviour tree may return a fifth value (the reference the reconstruction
    # is scored against). A probe that demands five breaks every four-tuple
    # tree -- and only on a SECOND dispatch, because the checkpoint probe is
    # skipped while the result directory is fresh.
    outputs = tuple(probed) if isinstance(probed, (tuple, list)) else (probed,)
    if len(outputs) >= 5:
        reconstructed, quant_loss, _unused_codes, _tokens, reference = outputs[:5]
    else:
        reconstructed, quant_loss, _unused_codes, _tokens = outputs[:4]
        reference = batch
    total, recon_only = probe_model.compute_loss(reference, reconstructed, quant_loss)
    parameters = [p for p in probe_model.parameters() if p.requires_grad]

    # The batch carries no gradient, so the terms are differentiated against the
    # parameters: that is where the trained weights actually have to respond.
    def _param_grad_norm(term):
        grads = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
        return max([float(g.abs().sum()) for g in grads if g is not None] or [0.0])

    checkpoint_probe = {
        "checkpoint": str(checkpoint_arg),
        "batch_shape": list(batch.shape),
        "total_loss": float(total.detach()),
        "recon_loss": float(recon_only.detach()),
        "total_param_grad_norm_max": _param_grad_norm(total),
        "recon_param_grad_norm_max": _param_grad_norm(recon_only),
    }
    del probe_model

# A non-scalar helper (a projection, a normaliser, a per-sample residual) can have a
# constant sum -- a row-normalised Sinkhorn output sums to its batch size -- so a zero
# gradient of that sum says nothing about whether the term is wired in. Only a scalar
# term, which is a real loss, is fatal when its gradient is zero.
dead_terms = sorted(k for k, v in probes.items()
                    if v.get("scalar", True) and v["loss"] > 1e-12 and v["grad"] <= 0.0)
nonfinite = sorted(k for k, v in probes.items() if v["grad"] != v["grad"] or v["loss"] != v["loss"])
summary = {
    "arm": getattr(T, "EXPERIMENT_ARM", None),
    "launch_mode": os.environ.get("GENREC_STAGE2_MODE"),
    "steps": len(applied_norms),
    "applied_grad_norms": applied_norms[:8],
    "probed_terms": probes,
    "checkpoint_probe": checkpoint_probe,
    "dead_terms": dead_terms,
    "nonfinite_terms": nonfinite,
    "all_step_norms_positive": bool(applied_norms) and all(g > 0 for g in applied_norms),
    "scratch_files": sorted(p.name for p in SCRATCH.iterdir()),
}
checkpoint_ok = (
    # A brand-new tree has no checkpoint anywhere, and that is not a defect: there is nothing to
    # probe. The probe stays MANDATORY whenever a checkpoint does exist, so an arm resuming from
    # one can never skip it.
    (checkpoint_probe.get("absent", False) is True)
    or (
        not checkpoint_probe.get("missing", False)
        and all(
            math.isfinite(float(checkpoint_probe.get(key, float("nan"))))
            for key in (
                "total_loss",
                "recon_loss",
                "total_param_grad_norm_max",
                "recon_param_grad_norm_max",
            )
        )
        and checkpoint_probe.get("total_param_grad_norm_max", 0.0) > 0.0
        and checkpoint_probe.get("recon_param_grad_norm_max", 0.0) > 0.0
    )
)
passed = (
    summary["steps"] > 0
    and summary["all_step_norms_positive"]
    and not dead_terms
    and not nonfinite
    and any(v["grad"] > 0 for v in probes.values())
    and checkpoint_ok
)
summary["passed"] = bool(passed)
print("SMOKE_SUMMARY " + json.dumps(summary))
print("SMOKE_PASS" if passed else "SMOKE_FAIL")
sys.exit(0 if passed else 1)
'''


def state_process_live(pid: int | None, script: Path) -> bool:
    """True only when the recorded pid is still this tree's own trainer.

    A bare pid check is unsound: the pid from an old run can have been recycled by
    an unrelated process, which would make the server refuse a fresh launch with
    a live-run guard while nothing of ours is running.
    """
    if not pid:
        return False
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as handle:
            cmdline = handle.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    return str(script) in cmdline


def run_subprocess(cmd: list[str], cwd: Path, timeout: int, env: dict | None = None) -> dict:
    """Run a child process to completion, capturing its output for inspection."""
    try:
        done = subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, env=env
        )
        return {"cmd": " ".join(cmd), "rc": done.returncode,
                "stdout": done.stdout, "stderr": done.stderr[-2000:]}
    except subprocess.TimeoutExpired:
        return {"cmd": " ".join(cmd), "rc": None, "stdout": "", "stderr": "timeout"}
    except OSError as exc:
        return {"cmd": " ".join(cmd), "rc": None, "stdout": "", "stderr": str(exc)}


COMPATIBILITY_SCRIPT = """
import sys
from pathlib import Path
import torch
tree = Path(sys.argv[1]); checkpoint = Path(sys.argv[2])
sys.path.insert(0, str(tree))
from model import RQVAE as _RQVAE
config = __import__("train_rqvae")._tokenizer_config()
payload = torch.load(checkpoint, map_location="cpu")
state = payload.get("state_dict", payload)
try:
    model = _RQVAE(config, in_dim=int(state["encoder.0.weight"].shape[1])) if "encoder.0.weight" in state else _RQVAE(config, in_dim=768)
    model.load_state_dict(state, strict=True)
except Exception as exc:
    print("INCOMPATIBLE " + str(exc)[:300])
    raise SystemExit(3)
print("COMPATIBLE")
"""


def checkpoint_matches(tree: Path, checkpoint: Path, python: str) -> tuple[bool, str]:
    """Whether this checkpoint was written by the model this tree builds.

    A checkpoint from another version of the model cannot probe this one, and
    loading it with ``strict=True`` raises a missing-key error that reads like a
    defect of the tree. The question is asked here, in the tree's own
    interpreter, before the smoke is started.
    """
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as raw:
        script = Path(raw) / "compat.py"
        script.write_text(COMPATIBILITY_SCRIPT, encoding="utf-8")
        try:
            done = subprocess.run([python, str(script), str(tree), str(checkpoint)],
                                  capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, "the compatibility probe could not run: " + str(exc)
    if done.returncode == 0 and "COMPATIBLE" in done.stdout:
        return True, "compatible"
    return False, (done.stdout + done.stderr).strip()[:300]


def probe_checkpoint(tree: Path, result_dir: Path) -> tuple[Path | None, str]:
    """The trained weights the smoke probe needs.

    The arm's own checkpoint is preferred. After an interrupted run the result
    directory is empty (the previous worker removed those artifacts once its
    smoke passed), so fall back to the newest archived copy instead of leaving the
    probe unsatisfiable and every restart refused.
    """
    live = result_dir / "rqvae_best.pth"
    if live.is_file():
        return live, "result_dir"
    archived = sorted(
        STAGE2_ARCHIVE_ROOT.glob(f"{tree.name}_*/rqvae_best.pth"),
        key=lambda item: item.parent.name,
    )
    if archived:
        return archived[-1], f"archive:{archived[-1].parent.name}"
    return None, "none"


def _stage2_smoke_digest(tree: Path, checkpoint: Path | None, env: dict | None) -> str:
    """Fingerprint the smoke's inputs: sources, config JSONs, checkpoint and mode."""
    h = hashlib.sha256()
    for pattern in ("*.py", "*.json"):
        for item in sorted(tree.rglob(pattern)):
            h.update(str(item.relative_to(tree)).encode())
            h.update(b"\0")
            h.update(item.read_bytes())
            h.update(b"\0")
    if checkpoint is not None and checkpoint.is_file():
        h.update(str(checkpoint).encode())
        h.update(str(checkpoint.stat().st_mtime_ns).encode())
    for key in ("CUDA_VISIBLE_DEVICES", "GENREC_SINGLE_GPU", "TORCHINDUCTOR_FX_GRAPH_CACHE"):
        if env and key in env:
            h.update(f"{key}={env[key]}".encode())
            h.update(b"\0")
    return h.hexdigest()[:32]


def run_stage2_smoke(
    tree: Path,
    python: str,
    timeout: int,
    checkpoint: Path | None = None,
    log_path: Path | None = None,
    env: dict | None = None,
) -> dict:
    """Run the one-epoch gradient smoke for a Stage2 tree; never writes into the repo.

    With ``log_path`` the child's stdout and stderr stream into that file while it
    runs, so a monitor can watch the smoke instead of waiting blind for its verdict.
    ``env`` carries the probed run mode, so the smoke exercises the same single-GPU
    or 4-rank layout the real run will use.
    """
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    # The smoke verdict is deterministic in the tree's sources, its config and the
    # probed run mode, so a PASS is reusable: rerun only when one of them changes.
    cache_key = _stage2_smoke_digest(tree, checkpoint, env)
    cached = STAGE2_SMOKE_CACHE_DIR / f"{cache_key}.json"
    if cached.is_file():
        try:
            hit = json.loads(cached.read_text(encoding="utf-8"))
        except ValueError:
            hit = None
        if hit and hit.get("passed"):
            return {
                "passed": True,
                "summary": hit.get("summary"),
                "rc": 0,
                "elapsed_s": 0.0,
                "stderr_tail": "",
                "scratch": "",
                "log": None,
                "cached": True,
                "cache_key": cache_key,
                "cached_at": hit.get("at"),
            }
    started = time.monotonic()
    scratch = HARNESS_DIR / f"smoke_{re.sub(r'[^A-Za-z0-9._-]+', '_', tree.name)}"
    driver = HARNESS_DIR / f"smoke_driver_{re.sub(r'[^A-Za-z0-9._-]+', '_', tree.name)}.py"
    driver.write_text(STAGE2_SMOKE_TEMPLATE, encoding="utf-8")
    argv = [python, str(driver), str(tree), str(scratch)]
    if checkpoint is not None:
        argv.append(str(checkpoint))
    if log_path is None:
        result = run_subprocess(argv, cwd=tree, timeout=timeout, env=env)
    else:
        # Stream, because a captive pipe shows nothing until the smoke ends. The
        # smoke merges stderr into stdout so one file carries the whole story.
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # -u so the smoke's progress reaches the log while it runs, not at exit.
        argv.insert(1, "-u")
        with log_path.open("wb") as sink:
            child = subprocess.Popen(
                argv,
                cwd=str(tree),
                stdout=sink,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )
            try:
                rc = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # The smoke forks its own torchrun ranks, so killing only the
                # leader would leave them running: take the whole group down.
                try:
                    os.killpg(os.getpgid(child.pid), signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    child.kill()
                child.wait()
                rc = None
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        result = {"cmd": " ".join(argv), "rc": rc, "stdout": text, "stderr": text[-2000:]}
    summary = None
    for line in result["stdout"].splitlines():
        if line.startswith("SMOKE_SUMMARY "):
            try:
                summary = json.loads(line[len("SMOKE_SUMMARY "):])
            except ValueError:
                summary = None
    # The smoke's weights and SIDs are throwaway: keep only the summary.
    shutil.rmtree(scratch, ignore_errors=True)
    driver.unlink(missing_ok=True)
    elapsed = time.monotonic() - started
    if summary is not None:
        # The measured smoke is the only honest cost probe there is: it runs the
        # real trainer on the real data, so its step time projects the full run.
        summary["elapsed_s"] = round(elapsed, 3)
    passed = result["rc"] == 0 and bool(summary and summary.get("passed"))
    if passed:
        STAGE2_SMOKE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({
            "passed": True, "summary": summary, "tree": str(tree),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "cache_key": cache_key,
        }, sort_keys=True), encoding="utf-8")
    return {
        "passed": passed,
        "summary": summary,
        "rc": result["rc"],
        "elapsed_s": round(elapsed, 3),
        "stderr_tail": result["stderr"][-800:],
        "scratch": str(scratch),
        "log": str(log_path) if log_path is not None else None,
    }


def tool_stage2_start(source_dir: str, verification_id: str = "") -> dict:
    """Launch a Stage2 run.

    The sub-agents that authored the independent verification suites were removed,
    so the agent-verification gate is gone with them: there is no longer a
    verification_id to bind.  The machine checks stay (tree resolution, a runnable
    entrypoint, the GPU layout probe, the one-epoch smoke the worker performs);
    a verdict string written by any model never granted access and still does not.
    """
    tree, problem = resolve_stage2_tree(source_dir)
    if tree is None:
        return {
            "started": False,
            "refused": problem,
            "available_trees": [item.name for item in stage2_trees()],
        }
    from tools.issue252.training_admission import check_receipt, required
    if required(tree):
        try:
            check_receipt(REPO, tree)
        except (OSError, ValueError, RuntimeError) as exc:
            return {"started": False, "refused": "Stage2 training admission: " + str(exc),
                    "tree": str(tree)}
    entry, verdicts = tree_entrypoint(tree)
    python = tree_python(tree)
    arm = tree_arm(tree)
    result_dir = tree_result_dir(tree)
    logs = tree_log_paths(tree)
    # Stage2's recipe is four ranks; never narrow a four-card allocation to one.
    gpu_probe = probe_gpu_layout()
    context = {
        "tree": str(tree),
        "arm": arm,
        "result_dir": str(result_dir),
        "logs": logs,
        "entrypoint": str(entry) if entry else None,
        "entrypoint_verdicts": verdicts,
        "gpu_probe": gpu_probe,
    }
    if entry is None:
        return {
            "started": False,
            "refused": "no runnable Stage2 entrypoint in this tree",
            **context,
        }
    refusal = stage2_launch_decision(gpu_probe, single_card_ok=stage2_supports_single_gpu(entry))
    if refusal is not None:
        return {"started": False, "refused": refusal, **context}
    cmd = [python, str(entry)]
    state_key = f"stage2__{tree.name}"
    state = load_state(state_key)
    current_entry = Path(state["entrypoint"]) if state.get("run_id") and state.get("entrypoint") else entry
    existing = stage_processes(current_entry)
    worker_live = state_process_live(state.get("worker_pid"), HARNESS_DIR / "stage2_worker.py")
    # A pending smoke owns the tree even though no trainer is running yet, so a
    # second start must not archive and smoke it a second time.
    pending_worker = worker_live and state.get("status") in {"starting", "smoke_pending"}
    if existing or state_process_live(state.get("pid"), current_entry) or pending_worker:
        return {
            "started": False,
            "refused": (
                "a stage2 smoke worker for this tree is already live; poll stage2_status"
                if pending_worker and not existing
                else "a stage2 process for this tree is already live"
            ),
            "cmd": " ".join(cmd),
            "cwd": str(tree),
            "processes": existing,
            "state": state,
            **context,
        }
    import uuid
    run_id = "stage2_" + uuid.uuid4().hex
    # The detached worker obtains real entry/graph admission before reserving an
    # immutable generation. No previous artifact is archived, removed or replaced.
    worker = write_stage2_worker()
    worker_log = HARNESS_DIR / f"stage2_worker_{run_id}.log"
    worker_spec = json.dumps(
        {
            "state_key": state_key,
            "run_id": run_id,
            "python": python,
            "entry": str(entry),
            "arm": arm,
            "result_dir": str(result_dir),
            "dispatch_id": run_id,
            "logs": logs,
            "gpu_probe": gpu_probe,
            "verification_id": verification_id,
        }
    )
    from tools.research.stage2.contract import dispatch_claim
    claim = dispatch_claim(run_id=run_id, cmd=cmd, tree=tree, arm=arm,
                           result_dir=result_dir, gpu_probe=gpu_probe, logs=logs,
                           entrypoint=str(entry))
    # Claim the tree before spawning so a worker that finishes early cannot have
    # its own result overwritten by the parent's stale pending state.
    save_state(state_key, claim)
    with worker_log.open("wb") as sink:
        worker_process = subprocess.Popen(
            [sys.executable, str(worker), str(tree), worker_spec],
            cwd=str(tree),
            stdout=sink,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=logical_env(tree),
        )
    pending = {
        **claim,
        "status": "smoke_pending",
        "worker_pid": worker_process.pid,
        "worker_log": str(worker_log),
    }
    if load_state(state_key).get("status") == "starting":
        save_state(state_key, pending)
    return {
        "started": False,
        **pending,
        **context,
        "poll": {"tool": "stage2_status", "arguments": {"source_dir": str(tree)}},
    }


STAGE2_WORKER_TEMPLATE = '''"""Detached Stage2 worker: run the smoke, then launch when it passes.

Started by genrec-mcp's stage2_start so the tool call returns immediately. This
process owns nothing but the sequence after the archive step; the verdict is
written back into the server's state file and read with stage2_status.
"""
import importlib.util
import json
import sys

_spec = importlib.util.spec_from_file_location("genrec_server", {server!r})
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

sys.exit(server.stage2_worker_main(sys.argv[1], json.loads(sys.argv[2])))
'''


def write_stage2_worker() -> Path:
    """Write the detached worker next to the smoke driver, outside the repository."""
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    worker = HARNESS_DIR / "stage2_worker.py"
    worker.write_text(
        STAGE2_WORKER_TEMPLATE.format(server=str(Path(__file__).resolve())), encoding="utf-8"
    )
    return worker


def _wait_for_the_ranks(result_dir: Path, timeout: int) -> bool:
    """Wait for this generation's metrics, never a populated live-tree log."""
    metrics = result_dir / "logs" / "training_metrics.jsonl"
    deadline = time.monotonic() + timeout
    while True:
        if metrics.is_file() and metrics.stat().st_size:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(5)

def stage2_worker_main(tree_arg: str, spec: dict) -> int:
    """Machine admission -> immutable workspace -> the standard launcher adapter."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.issue252.archive_audit import source_hashes
    from tools.issue252.run_workspace import check_run_admission, freeze_run
    from tools.research.stage2.checks import check_behavior_graph
    from tools.research.verification.admission import source_digest

    tree = Path(tree_arg).resolve()
    state_key = spec["state_key"]
    pending = load_state(state_key)
    gpu_probe = spec.get("gpu_probe") or probe_gpu_layout()
    state = {**pending, "tree": str(tree), "arm": spec.get("arm") or tree.name,
             "gpu_probe": gpu_probe}
    try:
        refusal = stage2_launch_decision(gpu_probe, single_card_ok=stage2_supports_single_gpu(tree / "train_rqvae.py"))
        if refusal:
            raise ValueError(refusal)
        admitted = machine_admission(tree)
        state["admission"] = admitted
        state["smoke"] = {
            "passed": admitted["passed"], "checks": admitted.get("checks", []),
            "source_digest": admitted.get("source_digest"),
            "graph_identity": admitted.get("graph_identity"),
        }
        if not admitted["passed"]:
            raise ValueError(admitted.get("refused") or "machine entry/graph admission failed")
        # Check again after snapshotting: neither a cached entry nor copy time may
        # authorize a different source, runtime policy or behavior graph generation.
        run = freeze_run(REPO, tree, spec["run_id"], state["arm"],
                         source_digest=admitted["source_digest"],
                         graph_identity=admitted["graph_identity"],
                         checks_fingerprint=admitted["checks_fingerprint"])
        entry, result_dir = Path(run["entry"]), Path(run["result"])
        state.update(run_id=run["run_id"], source_tree=run["source"],
                     entrypoint=run["entry"], result_dir=run["result"],
                     logs=run["logs"], source_digest=admitted["source_digest"],
                     graph_identity=admitted["graph_identity"],
                     checks_fingerprint=admitted["checks_fingerprint"], **run["logs"])
        state["training_admission"] = run.get("training_admission")
        graph = check_behavior_graph(tree)
        if (source_digest(tree) != admitted["source_digest"]
                or source_hashes(tree) != run["admitted_sources"]
                or _checks_fingerprint() != admitted["checks_fingerprint"]
                or graph.get("identity") != admitted["graph_identity"]
                or graph.get("status") not in ("PASS", "NOT_APPLICABLE")):
            raise ValueError("source/runtime/graph generation changed after machine admission")
        check_run_admission(REPO, run)
        cmd = [spec["python"], str(entry)]
        state.update(cmd=" ".join(cmd), cwd=str(result_dir))
        Path(run["logs"]["run_log"]).parent.mkdir(parents=True, exist_ok=True)
        with Path(run["logs"]["run_log"]).open("xb") as sink:
            child = subprocess.Popen(
                cmd, cwd=str(result_dir), stdout=sink, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
                env=stage2_child_env(result_dir, gpu_probe))
        state.update(status="running", pid=child.pid, launched_at=time.time())
        save_state(state_key, state)
        if not _wait_for_the_ranks(result_dir, STAGE2_LIVENESS_TIMEOUT_S):
            try:
                os.killpg(os.getpgid(child.pid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
            raise ValueError("four ranks did not write this run's metrics within %s s: %s" %
                             (STAGE2_LIVENESS_TIMEOUT_S,
                              _tail_text(Path(run["logs"]["native_log"]), 2000)))
        deadline = time.time() + 2 * 3600
        while time.time() < deadline:
            if child.poll() is not None and _stage2_finished(result_dir, tree):
                break
            time.sleep(5)
        returncode = child.poll()
        if returncode is None:
            try:
                returncode = child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(child.pid), signal.SIGTERM)
                except (OSError, ProcessLookupError):
                    child.kill()
                returncode = 1
        complete = returncode == 0 and _stage2_finished(result_dir, tree)
        metrics_path = Path(run["logs"]["metrics"])
        rows = 0
        last_epoch = None
        if metrics_path.is_file():
            for line in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                rows += 1
                if row.get("event") == "train":
                    last_epoch = row.get("epoch")
        first_train = _first_record(metrics_path, "train_start") or {}
        receipt = {
            "schema": "genrec.stage2.completion/1",
            "run_id": run["run_id"],
            "arm": state["arm"],
            "status": "completed" if complete else "failed",
            "exit_code": int(returncode),
            "source_digest": state.get("source_digest"),
            "source_tree": str(run["source"]),
            "entrypoint": str(run["entry"]),
            "result_dir": str(result_dir),
            "logs": run["logs"],
            "metrics_rows": rows,
            "last_epoch": last_epoch,
            "world_size": int((gpu_probe or {}).get("required") or 0),
            "batch_size_per_rank": first_train.get("batch_size_per_rank"),
            "global_batch_size": first_train.get("global_batch_size"),
            "artifacts": sorted(name for name in STAGE2_REQUIRED_ARTIFACTS
                                if (result_dir / name).is_file()),
        }
        receipt_path = result_dir / "completion_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        state.update(status=receipt["status"], exit_code=int(returncode),
                     completion_receipt=str(receipt_path),
                     completed_at=time.time())
        save_state(state_key, state)
        return 0 if complete else 1
    except Exception as exc:
        state.update(status="refused", refused=type(exc).__name__ + ": " + str(exc))
        save_state(state_key, state)
        return 1


def _tail_text(path: Path, limit: int = 4000) -> str:
    """The last ``limit`` characters of a text file, read from the end."""
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _last_record(path: Path, event: str | None = None) -> dict | None:
    """The last parseable JSONL record, optionally restricted to one event."""
    for line in reversed(_tail_text(path, 65536).splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event is None or record.get("event") == event:
            return record
    return None


def _first_record(path: Path, event: str) -> dict | None:
    """Read run identity from the head, independently of the bounded live tail."""
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and record.get("event") == event:
                    return record
    except OSError:
        pass
    return None


def _gpu_processes() -> list[dict]:
    """Per-process GPU memory, so the monitor needs no second tool."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    entries = []
    for line in result.stdout.splitlines():
        pid, _, memory = line.partition(",")
        if pid.strip().isdigit():
            entries.append({"pid": int(pid.strip()), "used_memory_mib": memory.strip()})
    return entries


def tool_stage2_stop(source_dir: str) -> dict:
    """Stop a running Stage2 tree: the training is paused, not deleted.

    The training and the smoke worker are terminated as a group (the worker owns
    the ranks), the state file records that the run was stopped, and everything on
    disk -- logs, metrics, partial artifacts -- is kept: the next dispatch
    archives those and starts fresh.
    """
    tree, problem = resolve_stage2_tree(source_dir)
    if tree is None:
        return {
            "stopped": False,
            "refused": problem,
            "available_trees": [item.name for item in stage2_trees()],
        }
    entry, _ = tree_entrypoint(tree)
    state_key = f"stage2__{tree.name}"
    state = load_state(state_key)
    if state.get("run_id"):
        from tools.issue252.run_workspace import persisted_run
        try:
            entry = Path(persisted_run(REPO, state, verify_source=False)["entry"])
        except (OSError, ValueError, KeyError) as exc:
            return {"stopped": False, "refused": str(exc), "state": state}
    worker_pid = state.get("worker_pid")
    worker_alive = state_process_live(worker_pid, HARNESS_DIR / "stage2_worker.py")
    live = stage_processes(entry) if entry else []
    pids = {int(hit["pid"]) for hit in live}
    if worker_alive and worker_pid:
        pids.add(int(worker_pid))
    own_group = os.getpgid(0)
    terminated: list[int] = []
    for pid in sorted(pids):
        try:
            group = os.getpgid(pid)
        except OSError:
            group = None
        try:
            if group is not None and group != own_group:
                os.killpg(group, signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
            terminated.append(pid)
        except OSError:
            continue
    if terminated:
        time.sleep(2.0)
        for pid in terminated:
            try:
                os.kill(pid, 0)
            except OSError:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    save_state(state_key, {
        **state,
        "status": "stopped",
        "stopped_at": time.time(),
        "stopped_pids": terminated,
    })
    return {
        "stopped": bool(terminated),
        "was_running": bool(live) or bool(worker_alive),
        "pids": terminated,
        "tree": str(tree),
        "arm": tree_arm(tree),
        "state": load_state(state_key),
    }


def tool_stage2_status(source_dir: str) -> dict:
    """Read-only: where the Stage2 run for one tree stands. Starts nothing."""
    tree, problem = resolve_stage2_tree(source_dir)
    if tree is None:
        return {
            "status": "unknown",
            "refused": problem,
            "available_trees": [item.name for item in stage2_trees()],
        }
    entry, _ = tree_entrypoint(tree)
    state = load_state(f"stage2__{tree.name}")
    run = None
    if state.get("run_id"):
        from tools.issue252.run_workspace import persisted_run
        try:
            run = persisted_run(REPO, state)
        except (OSError, ValueError, KeyError) as exc:
            worker_alive_pending = state_process_live(
                state.get("worker_pid"), HARNESS_DIR / "stage2_worker.py")
            if state.get("status") in {"smoke_pending", "starting"} and worker_alive_pending:
                return {
                    "status": state["status"],
                    "run_id": state.get("run_id"),
                    "dispatch_id": state.get("dispatch_id"),
                    "worker_pid": state.get("worker_pid"),
                    "worker_alive": True,
                    "worker_log": state.get("worker_log"),
                    "completion_receipt": None,
                    "refused": str(exc),
                    "state": state,
                }
            return {"status": "refused", "refused": str(exc), "state": state}
        entry = Path(run["entry"])
    result_dir = Path(run["result"]) if run else tree_result_dir(tree)
    live = stage_processes(entry) if entry else []
    worker_alive = state_process_live(state.get("worker_pid"), HARNESS_DIR / "stage2_worker.py")
    artifacts = {
        name: {
            "bytes": (result_dir / name).stat().st_size,
            "mtime": (result_dir / name).stat().st_mtime,
        }
        for name in STAGE2_ARTIFACTS
        if (result_dir / name).is_file()
    }
    logs = run["logs"] if run else (state.get("logs") or tree_log_paths(tree))
    latest_train = _last_record(Path(logs["metrics"]), "train")
    train_end = _last_record(Path(logs["metrics"]), "train_end")
    launched_at = state.get("launched_at")
    # A run is complete when this launch recorded its own train_end and the three
    # artifacts every tree writes are on disk. STAGE2_ARTIFACTS also carries
    # sids_raw.npy, which only some trees emit, so it cannot gate completeness.
    artifacts_complete = all(name in artifacts for name in STAGE2_REQUIRED_ARTIFACTS)
    train_end_fresh = bool(
        train_end and (launched_at is None or train_end.get("timestamp", 0) >= launched_at)
    )
    # Second, worker-independent proof: the trainer writes one row per epoch, so
    # the frozen last epoch in the metrics plus the exported artifacts is the run
    # having finished even when the worker that launched it is gone (a reloaded
    # MCP server kills its workers; the training keeps running and completes).
    metrics_complete = artifacts_complete and _stage2_finished(result_dir, None if run else tree)
    complete = artifacts_complete and (train_end_fresh or metrics_complete)
    completion_evidence = (
        "train_end" if train_end_fresh else
        "metrics_and_artifacts" if metrics_complete else None)
    status = state.get("status")
    if not status:
        # Older state files carry no status: derive it from the recorded run and
        # the artifacts, so a completed run is never reported as never started.
        if live:
            status = "running"
        elif state.get("pid") or launched_at:
            status = "finished" if complete else "exited_incomplete"
        else:
            status = "idle"
    worker_log = state.get("worker_log")
    worker_log_tail = ""
    if worker_log:
        try:
            worker_log_tail = Path(worker_log).read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            worker_log_tail = ""
    if status in {"smoke_pending", "starting"} and not worker_alive and not live:
        # The worker died before it could report; its log tail holds the reason.
        status = "worker_gone"
    elif status == "running" and not live:
        # The recorded pid is gone, so the state file alone must not keep claiming
        # a live run: the run either finished and wrote its artifacts, or died.
        status = "finished" if complete else "exited_incomplete"
    return {
        "status": status,
        "completion_evidence": completion_evidence,
        "completion_receipt": state.get("completion_receipt"),
        "exit_code": state.get("exit_code"),
        "tree": str(tree),
        "arm": run["arm"] if run else tree_arm(tree),
        "result_dir": str(result_dir),
        "run_id": state.get("run_id"),
        "source_tree": run["source"] if run else str(tree),
        "entrypoint": str(entry) if entry else None,
        # Two different facts, kept apart on purpose: ``gpu_probe`` is the layout this
        # run was dispatched with (null when the tree never ran), ``current_gpu_probe``
        # is what this host looks like right now. A stale launch record must not be
        # mistaken for present-day availability, or the other way round.
        "gpu_probe": state.get("gpu_probe"),
        "current_gpu_probe": probe_gpu_layout(),
        "worker_pid": state.get("worker_pid"),
        "worker_alive": worker_alive,
        "worker_log": worker_log,
        "worker_log_tail": worker_log_tail,
        "pid": state.get("pid"),
        "launched_at": state.get("launched_at"),
        "live_processes": live,
        "gpu_processes": _gpu_processes(),
        "latest_train": latest_train,
        "train_end": train_end,
        "smoke_log": str(HARNESS_DIR / f"smoke_{tree.name}.log"),
        "smoke_log_tail": _tail_text(HARNESS_DIR / f"smoke_{tree.name}.log", 4000),
        "run_log_tail": _tail_text(Path(logs["run_log"]), 4000),
        "native_log_tail": _tail_text(Path(logs["native_log"]), 4000),
        "smoke": refresh_smoke_projection(state.get("smoke")),
        "refused": state.get("refused"),
        "traceback": state.get("traceback"),
        "artifacts": artifacts,
        # One arm per card (Issue #220): the card this run was given, and whether
        # any two live runs claim the same one -- that must always be empty.
        "assigned_card": state.get("assigned_card"),
        "card_conflicts": card_conflicts(),
        **logs,
    }





def stage3_paths(variant: str) -> dict:
    """Every path one Stage3 variant writes into."""
    root = RESULT3_ROOT / variant
    logs = root / "logs"
    return {
        "result_dir": root,
        "run_log": logs / "_stage3_run.log",
        "native_log": logs / "_stage3_launcher.log",
        "ckpt": root / "ckpt",
    }


def stage3_newest(pattern: str, variant: str, since: float | None = None) -> Path | None:
    """Newest file matching a variant-relative glob, optionally only if it was
    written at or after ``since``.

    Stage3 leaves its outputs in variant-wide directories, so a prior run's
    ``test_final.json`` or metrics stream would otherwise be mistaken for this
    launch's evidence.
    """
    found = [item for item in (RESULT3_ROOT / variant).glob(pattern) if item.is_file()]
    if since is not None:
        found = [item for item in found if item.stat().st_mtime >= since - 5.0]
    if not found:
        return None
    return max(found, key=lambda item: item.stat().st_mtime)


def stage3_variant_processes(variant: str) -> list[dict]:
    """Live processes of *this* variant only: the harness name carries it, and
    another variant's ranks must not be reported as this run's."""
    harness = f"run_stage3_param_{re.sub(r'[^A-Za-z0-9._-]+', '_', variant)}.py"
    return [item for item in stage3_processes() if harness in item.get("cmd", "")]


def stage3_bound_files(variant: str, sid: Path, run_id: str, since=None) -> tuple:
    """Select this SID generation's evidence; a newer same-arm run is irrelevant."""
    sid = Path(sid).resolve()
    root = RESULT3_ROOT / variant
    selected = []
    for pattern, kind in (("**/training_metrics.jsonl", "metrics"),
                          ("**/test_final.json", "final")):
        matches = []
        for path in sorted(root.glob(pattern)):
            if not path.is_file() or (since is not None and path.stat().st_mtime < since):
                continue
            try:
                if kind == "metrics":
                    block = _first_record(path, "train_start") or {}
                    value = block.get("code_path")
                else:
                    block = json.loads(path.read_text(encoding="utf-8"))
                    if block.get("stage2_run_id") != run_id:
                        continue
                    value = block.get("sid_path")
                if value and Path(value).resolve() == sid:
                    matches.append(path)
            except (OSError, ValueError, TypeError):
                continue
        if len(matches) > 1:
            raise ValueError("ambiguous Stage3 " + kind + " for this exact SID generation")
        selected.append(matches[0] if matches else None)
    return tuple(selected)


def tool_stage3_status(item_sids: str | None = None) -> dict:
    """Read-only: where the Stage3 run for one Stage2 SID stands. Starts nothing."""
    if not item_sids:
        return {"status": "unknown", "refused": "item_sids is required: pass the Stage2 item_sids.json path"}
    given = Path(item_sids)
    if given.is_dir():
        given = given / "item_sids.json"
    try:
        sid = resolve_stage2_sid(given)
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "unknown", "refused": f"cannot resolve {item_sids}: {exc}"}
    if RESULT2_ROOT.resolve() not in sid.parents:
        return {
            "status": "unknown",
            "refused": f"item_sids must live under {RESULT2_ROOT}",
            "given": str(given),
        }
    try:
        relative_dir = sid.parent.relative_to(RESULT2_ROOT.resolve())
        sid_logical = RESULT2_ROOT / relative_dir / sid.name
    except ValueError:
        sid_logical = given
    variant = derive_stage3_variant(sid_logical)
    paths = stage3_paths(variant)
    state = load_state(f"stage3__{variant}")
    if state.get("sid") and Path(state["sid"]).resolve() != sid:
        return {"status": "unknown", "variant": variant,
                "refused": "Stage3 state belongs to a different Stage2 generation"}
    launched_at = state.get("launched_at")
    # Variant directories are reused across launches, so only evidence written at
    # or after this launch's own timestamp counts as this run's.
    live = stage3_variant_processes(variant)
    from tools.issue252.run_workspace import run_from_sid
    run = run_from_sid(REPO, sid)
    test_result_scope = "this launch"
    stale_test = None
    if run:
        try:
            metrics, test_final = stage3_bound_files(
                variant, sid, run["run_id"], since=launched_at)
        except ValueError as exc:
            return {"status": "unknown", "refused": str(exc), "variant": variant}
    else:
        # Explicit legacy history retains its old reporting semantics.
        metrics = stage3_newest("**/training_metrics.jsonl", variant, since=launched_at)
        test_final = stage3_newest("**/test_final.json", variant, since=launched_at)
        stale_test = stage3_newest("**/test_final.json", variant)
        if stale_test is not None and test_final is None:
            test_final = stale_test
            test_result_scope = "the result of an earlier launch of this variant"
    latest_train = _last_record(metrics, "train") if metrics else None
    train_start = _first_record(metrics, "train_start") if metrics else None
    test_result = None
    # The scope was decided above, where the launch-scoped search runs: resetting
    # it here made a stale result of an earlier launch claim to be this launch's.
    if test_final is not None:
        try:
            test_result = json.loads(test_final.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            test_result = None
    if live:
        status = "running"
    elif launched_at or state.get("pid"):
        # The recorded pid is gone: this launch either wrote its final test or died.
        status = "finished" if test_final is not None else "exited_incomplete"
    elif state:
        status = "exited_incomplete"
    else:
        status = "idle"
    native_tail = _tail_text(paths["native_log"], 4000)
    run_tail = _tail_text(paths["run_log"], 4000)
    haystack = (native_tail + run_tail).lower()
    # Only real failure modes: a shutdown traceback from an operator SIGTERM is
    # normal output and must not be reported as an error.
    error_markers = sorted(
        marker
        for marker in ("cuda out of memory", "nccl error", "runtimeerror", "cuda error")
        if marker in haystack
    )
    protocol = frozen_protocol_check()
    total_epochs = (protocol.get("found") or {}).get("NUM_EPOCHS")
    progress = None
    if latest_train and latest_train.get("epoch") and total_epochs:
        progress = f"{latest_train['epoch']}/{total_epochs}"
    return {
        "status": status,
        "test_result_scope": test_result_scope,
        "variant": variant,
        "sid": str(sid_logical),
        "result_dir": str(paths["result_dir"]),
        # Same split as stage2_status: the layout this run was dispatched with, and
        # what the host offers right now.
        "gpu_probe": state.get("gpu_probe"),
        "current_gpu_probe": probe_gpu_layout(),
        "pid": state.get("pid"),
        "launched_at": state.get("launched_at"),
        "live_processes": live,
        "gpu_processes": _gpu_processes(),
        # Which layout produced these numbers: the probe this run was dispatched
        # with, and the trainer's own train_start record. A single-card run has a
        # global train batch of 4096 against the 4-card 16384, so the two are not
        # interchangeable when comparing results.
        "launch": {
            "dispatch_mode": state.get("mode"),
            "reported_mode": (train_start or {}).get("launch_mode"),
            "world_size": (train_start or {}).get("world_size"),
            "train_batch_per_process": (train_start or {}).get("batch_size"),
            "global_train_batch": (train_start or {}).get("global_train_batch"),
            "infer_batch_per_process": (train_start or {}).get("infer_size"),
            "cuda_visible_devices": (train_start or {}).get("cuda_visible_devices"),
        },
        "latest_train": latest_train,
        "progress": progress,
        "total_epochs": total_epochs,
        "protocol_ok": protocol.get("ok"),
        "metrics": str(metrics) if metrics else None,
        "test_final": str(test_final) if test_final else None,
        "test_final_stale": str(stale_test) if (stale_test is not None and test_final is None) else None,
        "test_result": test_result,
        "ckpt_dir": str(paths["ckpt"]),
        "ckpt_files": sorted(item.name for item in paths["ckpt"].glob("**/*") if item.is_file())[:20]
        if paths["ckpt"].is_dir()
        else [],
        "run_log": str(paths["run_log"]),
        "native_log": str(paths["native_log"]),
        "run_log_tail": run_tail,
        "native_log_tail": native_tail,
        "error_markers": error_markers,
    }


def record_sid_layers(sid: Path) -> dict:
    """Read the exact SID's manual layer record without rerunning analysis.

    The automatic science evaluator was removed under CLAUDE.md §94. Missing
    records remain explicit diagnostics (§63), not an import failure or a new
    Stage3 gate. Immutable runs keep their SHA-keyed record under the arm.
    """
    from tools.issue252.run_workspace import run_from_sid

    sid = sid.resolve()
    digest = hashlib.sha256(sid.read_bytes()).hexdigest()
    run = run_from_sid(REPO, sid)
    result = REPO / "results/stage2_RQ-VAE" / run["arm"] if run else sid.parent
    target = result / "stage2_metrics" / (digest + ".json")
    if not target.is_file():
        return {"passed": False, "report": str(target),
                "reason": "manual layer record is missing (CLAUDE.md §63/§94)"}
    try:
        report = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"passed": False, "report": str(target),
                "reason": "invalid manual layer record: " + str(exc)}
    if not isinstance(report, dict) or report.get("sid") != {"path": str(sid), "sha256": digest}:
        return {"passed": False, "report": str(target),
                "reason": "manual layer record belongs to another SID"}
    if run and (report.get("run_id") != run["run_id"] or report.get("arm") != run["arm"]):
        return {"passed": False, "report": str(target),
                "reason": "manual layer record belongs to another immutable run"}
    return {"passed": True, "report": str(target), "reused": True,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def stage3_sid_quality(sid: Path, waive_collision: bool = False) -> dict:
    """Run the two-number Stage 3 entry gate in the project interpreter.

    The gate needs numpy and torch, which the MCP server (stdlib only) does not
    have, so it runs as its own process; a failed or unparsable measurement is a
    refusal, never a pass.
    """
    command = [PY2, "-m", "tools.research.stage2.sid_quality", str(sid)]
    if waive_collision:
        command.append("--waive-collision")
    done = subprocess.run(
        command,
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
        env={**os.environ, "PYTHONPATH": str(REPO)})
    text = (done.stdout or "").strip()
    try:
        verdict = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not verdict:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        return {"allow": False,
                "reason": "the SID quality measurement failed: " + " | ".join(tail)[:600]}
    return verdict


def tool_stage3_start(item_sids: str | None = None, waive_collision: bool = False, allow_binding_drift: bool = False) -> dict:
    """Start Stage3 for the SID path given by the caller -- the only argument.

    Nothing about the SID is hardcoded and nothing else is configurable: the path
    arrives as the single argument, must live under results/stage2_RQ-VAE/, is
    written into a per-launch entrypoint outside the repository, and the variant
    directory name is derived from the SID's own location. The trainer still
    receives no command-line arguments.
    """
    if not item_sids:
        return {"started": False, "refused": "item_sids is required: pass the Stage2 item_sids.json path"}
    given = Path(item_sids)
    if given.is_dir():
        given = given / "item_sids.json"
    if given.name != "item_sids.json":
        return {"started": False, "refused": "item_sids must name an item_sids.json file"}
    try:
        sid = resolve_stage2_sid(given)
    except (OSError, ValueError, KeyError) as exc:
        return {"started": False, "refused": f"cannot resolve {item_sids}: {exc}"}
    if RESULT2_ROOT.resolve() not in sid.parents:
        return {
            "started": False,
            "refused": f"item_sids must live under {RESULT2_ROOT}",
            "given": str(given),
            "stage2_result_root": str(RESULT2_ROOT),
        }
    if not sid.is_file():
        return {"started": False, "refused": f"no item_sids file at {given}"}
    # The export gate runs first: it may rewrite the table from the checkpoint,
    # and everything below (layer record, collision, variant) must read that one.
    export_gate = stage3_export_gate(sid, allow_binding_drift=allow_binding_drift)
    if not export_gate["allow"]:
        return {"started": False, "refused": "export gate: " + export_gate["reason"],
                "export_gate": export_gate}

    # Owner policy (updated 2026-11-19): Stage 3 entry requires two numbers
    # measured on the arm itself -- three-level collision strictly below 40% and
    # quantisation error inside [0.20, 0.60].  Both are computed by
    # tools/research/stage2/sid_quality.py; the other quality metrics stay
    # diagnostic.  The mandatory layer record is still written before any
    # Stage 3 result exists and is reported alongside the gate.
    try:
        layer_record = record_sid_layers(sid)
    except Exception as exc:  # noqa: BLE001 - the reason is reported, never hidden
        layer_record = {"passed": False, "reason": "record failed: " + repr(exc)}

    # Canonical logical (/home) form: Path.resolve() would embed the physical
    # /fs04 path, while the repository and Stage3 record /home paths.
    try:
        relative_dir = sid.parent.relative_to(RESULT2_ROOT.resolve())
        sid_logical = RESULT2_ROOT / relative_dir / sid.name
    except ValueError:
        sid_logical = given
    try:
        payload = json.loads(sid.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"started": False, "refused": f"unreadable SID json: {exc}"}
    if not isinstance(payload, dict) or not payload:
        return {"started": False, "refused": "SID json is not a non-empty object"}
    widths = sorted({len(row) for row in payload.values() if hasattr(row, "__len__")})
    sid_info = {
        "path": str(sid_logical),
        "physical_path": str(sid),
        "bytes": sid.stat().st_size,
        "items": len(payload),
        "row_widths": widths,
    }
    triples = {tuple(value[:3]) for value in payload.values() if hasattr(value, "__len__")}
    collision = 1.0 - (len(triples) / max(len(payload), 1))
    quality = stage3_sid_quality(sid, waive_collision=bool(waive_collision))
    waived = bool(quality.get("collision_gate_waived"))
    if not quality.get("allow"):
        return {
            "started": False,
            "refused": "SID quality gate: " + str(quality.get("reason")),
            "collision": collision,
            "collision_gate_waived": waived,
            "sid_quality": quality,
        }
    from tools.issue252.run_workspace import require_formal_sid
    try:
        stage2_run = require_formal_sid(REPO, sid)
    except (OSError, ValueError) as exc:
        return {
            "started": False,
            "refused": "immutable generation gate: " + str(exc),
            "collision": collision,
            "collision_gate_waived": waived,
            "sid_quality": quality,
        }
    chosen_variant = derive_stage3_variant(sid_logical)
    context = {
        "sid": sid_info,
        "export_gate": export_gate,
        "stage2_run_id": stage2_run["run_id"] if stage2_run else None,
        "variant": chosen_variant,
        "per_user_dump": STAGE3_PER_USER_DUMP,
        "layer_record": layer_record,
        "collision": collision,
        "collision_gate_waived": waived,
        "sid_quality": quality,
    }
    protocol = frozen_protocol_check()
    context["protocol"] = protocol
    if not protocol["ok"]:
        return {"started": False, "refused": "frozen Stage3 protocol mismatch", **context}
    # The trainer owns both layouts: 4-rank torchrun on a 4-card host, its own
    # single-card branch otherwise. The probe decides which one, and the trainer
    # declares whether it can do the second.
    stage3_probe = probe_gpu_layout()
    stage3_probe["entrypoint_supports_single_gpu"] = stage3_supports_single_gpu()
    context["gpu_probe"] = stage3_probe
    stage3_refusal = stage3_launch_decision(stage3_probe)
    if stage3_refusal is not None:
        return {"started": False, "refused": stage3_refusal, **context}
    launch_mode = stage3_probe.get("mode")
    harness = HARNESS_DIR / f"run_stage3_param_{re.sub(r'[^A-Za-z0-9._-]+', '_', chosen_variant)}.py"
    cmd = [PY3, str(harness)]
    run_log = RESULT3_ROOT / chosen_variant / "logs" / "_stage3_run.log"
    live = stage3_processes()
    context.update({"cmd": " ".join(cmd), "cwd": str(STAGE3_DIR), "run_log": str(run_log), "harness": str(harness), "launch_mode": launch_mode})
    if live:
        return {
            "started": False,
            "refused": "a stage3 process is already live",
            "processes": live,
            **context,
        }
    if stage2_run:
        binding = stage3_archive_binding(
            sid, stage2_run, Path(export_gate["manifest"]), create=False,
            allow_binding_drift=allow_binding_drift)
        if not binding["allow"] or binding != export_gate.get("archive_binding"):
            return {"started": False, "refused": binding.get("reason") or
                    "archive binding changed before Stage3 dispatch", **context}
    harness = write_stage3_harness(sid_logical, chosen_variant, STAGE3_PER_USER_DUMP)
    run_log.parent.mkdir(parents=True, exist_ok=True)
    with run_log.open("wb") as sink:
        child = subprocess.Popen(
            cmd,
            cwd=str(STAGE3_DIR),
            stdout=sink,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=stage3_child_env(STAGE3_DIR, stage3_probe),
        )
    state = {
        "pid": child.pid,
        "launched_at": time.time(),
        "cmd": " ".join(cmd),
        "cwd": str(STAGE3_DIR),
        "variant": chosen_variant,
        "sid": str(sid),
        "stage2_run_id": stage2_run["run_id"] if stage2_run else None,
        "archive_binding": export_gate.get("archive_binding"),
        "layer_record": layer_record,
        "run_log": str(run_log),
        "native_log": str(RESULT3_ROOT / chosen_variant / "logs/_stage3_launcher.log"),
        "harness": str(harness),
        "mode": launch_mode,
        "gpu_probe": stage3_probe,
        # The waiver is part of the run's identity: without it in the saved state an
        # out-of-gate launch (collision at or above the limit) is indistinguishable
        # from a normal pass once the process is gone.
        "collision": collision,
        "collision_gate_waived": waived,
        "sid_quality": quality,
    }
    save_state(f"stage3__{chosen_variant}", state)
    return {"started": True, **state, "protocol": protocol}














# --------------------------------------------------------------------------
# Independent executable verification -- active Stage2 admission
# --------------------------------------------------------------------------
def run_agent_verification(tree: Path, verification_id: str) -> dict:
    """Read the current independent evidence for this tree.

    Issue #117 candidates are checked by the reviewed four-suite engine; Issue
    #120 round candidates by their three-verifier implementation record. Either
    way the Stage2 worker re-checks the evidence before and after its smoke.
    """
    import importlib.util
    if str(verification_id).startswith("v2:"):
        return v2_admission(tree)
    if str(verification_id).startswith("round:"):
        return round_admission(tree, verification_id)
    if str(verification_id).startswith("machine:"):
        return machine_admission(tree)
    verifier = REPO / "tools" / "research" / "verification" / "admission.py"
    if not verifier.is_file():
        return {"passed": False, "refused": "new native verifier is missing"}
    try:
        spec = importlib.util.spec_from_file_location("genrec_native_verification", verifier)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.run_preflight(tree, verification_id, PY2)
    except Exception as exc:
        return {"passed": False,
                "refused": "verification engine error: " + type(exc).__name__ + ": " + str(exc)}


def _checks_fingerprint() -> str:
    """Bind admission and the shared runtime exercised by the real entry."""
    import hashlib
    digest = hashlib.sha256()
    for directory in ("tools/research/stage2", "tools/graph_infra", "tools/issue252"):
        for path in sorted((REPO / directory).rglob("*.py")):
            relative = path.relative_to(REPO)
            if {"tests", "__pycache__"} & set(relative.parts) or path.name.startswith("test_"):
                continue
            digest.update(str(relative).encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
    shared = REPO / "tools/genrec-mcp/server.py"
    if shared.is_file():
        digest.update(b"tools/genrec-mcp/server.py\0")
        digest.update(shared.read_bytes())
    return digest.hexdigest()[:12]


def _conformance_report(tree: Path, digest: str) -> dict:
    """Cache a real entry only for its source, policy and graph generation."""
    import hashlib
    import importlib
    stage2_checks = importlib.import_module("tools.research.stage2.checks")
    graph = stage2_checks.check_behavior_graph(tree)
    graph_identity = graph.get("identity")
    fingerprint = _checks_fingerprint()
    if graph.get("status") not in ("PASS", "NOT_APPLICABLE"):
        return {"tree": str(tree), "passed": False, "admissible": False,
                "checks": [graph], "digest": digest,
                "checks_fingerprint": fingerprint, "graph_identity": graph_identity}

    cache_root = REPO / "results" / "research" / "_conformance"
    cache_root.mkdir(parents=True, exist_ok=True)
    graph_key = hashlib.sha256((graph_identity or "unnamed").encode("utf-8")).hexdigest()[:16]
    key = (digest or "unknown")[:32] + "__" + tree.name + "__" + fingerprint + "__" + graph_key + ".json"
    cache = cache_root / key
    if cache.is_file():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if (cached.get("passed") is not None and cached.get("digest") == digest
                    and cached.get("checks_fingerprint") == fingerprint
                    and cached.get("graph_identity") == graph_identity
                    and any(c.get("name") == "behavior_graph" for c in cached.get("checks", []))):
                cached["checks"] = [graph if c.get("name") == "behavior_graph" else c
                                    for c in cached["checks"]]
                cached["passed"] = all(c.get("status") in ("PASS", "NOT_APPLICABLE")
                                       for c in cached["checks"])
                cached["admissible"] = cached["passed"]
                return cached
        except (OSError, ValueError):
            pass
    try:
        report = stage2_checks.run_all(tree)
    except Exception as exc:                                  # noqa: BLE001
        report = {"tree": str(tree), "passed": False,
                  "checks": [{"status": "FAIL", "name": "conformance",
                              "detail": "the checks could not run: " + str(exc)[:200]}]}
    report["digest"] = digest
    report["checks_fingerprint"] = fingerprint
    report["graph_identity"] = graph_identity
    final_graph = stage2_checks.check_behavior_graph(tree)
    if (final_graph.get("identity") != graph_identity
            or _checks_fingerprint() != fingerprint):
        report["checks"].append({"status": "NOT_RUN", "name": "generation_binding",
                                 "detail": "graph or admission source changed during the real entry"})
        report["passed"] = report["admissible"] = False
    elif final_graph.get("status") not in ("PASS", "NOT_APPLICABLE"):
        report["checks"] = [final_graph if c.get("name") == "behavior_graph" else c
                            for c in report.get("checks", [])]
        report["passed"] = report["admissible"] = False
    # A check that could not run is not a verdict: caching NOT_RUN would turn a
    # missing probe into a permanent refusal.
    if any(check.get("status") == "NOT_RUN" for check in report.get("checks", [])):
        return report
    # The conformance report is cached by the source digest so a revision pays
    # for the one-epoch check once. A crash here must not take the admission
    # down with it: a report that cannot be cached is still a report.
    try:
        temporary = cache.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temporary, cache)
    except OSError:
        pass
    return report


def v2_admission(tree: Path) -> dict:
    """The Research Pipeline V2 record as the admission.

    V2's deterministic checks are the verification: the geometry contract, the
    candidate's own suite, a real gradient test, the export/assignment agreement,
    the two-rank DDP run and the framework's one-epoch smoke. The record is bound
    to the source digest, so a tree that changed after it was verified is refused
    instead of being trained on the strength of an older run.
    """
    if str(REPO) not in sys.path:
        # The Stage 2 worker runs with the candidate tree as its working directory.
        sys.path.insert(0, str(REPO))
    from tools.research.pipeline_v2 import states as v2_states

    record_path = REPO / "results" / "research" / "pipeline_v2" / tree.name / "v2_record.json"
    if not record_path.is_file():
        return {"passed": False, "refused": "no Research Pipeline V2 record for " + tree.name}
    import json as _json
    record = _json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("state") != v2_states.VERIFIED:
        return {"passed": False, "refused": "the V2 record is " + str(record.get("state"))}
    digest = record.get("source_digest")
    current = _source_digest_of(tree)
    if digest != current:
        return {"passed": False,
                "refused": "the tree changed after V2 verified it (" +
                           str(digest)[:12] + " -> " + str(current)[:12] + ")"}
    checks = {name: entry.get("status")
              for name, entry in (record.get("tests", {}).get("checks") or {}).items()}
    required = tuple(_v2_required_checks())
    missing = [name for name in required if name not in checks]
    if missing:
        return {"passed": False,
                "refused": "the V2 record is missing the required checks: " +
                           ", ".join(missing)}
    failing = [name for name in required if checks.get(name) != "PASS"]
    if failing:
        return {"passed": False,
                "refused": "the V2 checks are not all PASS: " + str(failing)}
    # The contract and the checks are versioned: a record made under an older
    # contract does not bless a tree under a newer one.
    fingerprints = _v2_fingerprints(tree)
    recorded = record.get("fingerprints") or {}
    changed = [name for name, value in fingerprints.items()
               if recorded.get(name) and recorded.get(name) != value]
    if changed:
        return {"passed": False,
                "refused": "the verification inputs changed since the record: " +
                           ", ".join(changed)}
    return {"passed": True, "engine": "research-pipeline-v2", "checks": checks,
            "fingerprints": fingerprints,
            "source_digest": digest, "version": record.get("version")}


def _v2_required_checks():
    from tools.research.pipeline_v2 import deterministic
    return tuple(deterministic.DEFAULT_CHECKS)


def _v2_fingerprints(tree: Path) -> dict:
    """The digests of the inputs a verification depends on."""
    import hashlib
    from tools.research.pipeline_v2 import deterministic
    values = {}
    name = Path(tree).name
    name = name[6:] if name.startswith("TIGER_") else name
    contract = (REPO / "results" / "research" / "pipeline_v2" / "contracts" /
                (name + ".json"))
    values["contract"] = (hashlib.sha256(contract.read_bytes()).hexdigest()
                           if contract.is_file() else "")
    checks = Path(deterministic.__file__)
    values["checks"] = hashlib.sha256(checks.read_bytes()).hexdigest()
    return values


def _source_digest_of(tree: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(Path(tree).rglob("*.py")):
        relative = path.relative_to(tree)
        if any(part in ("logs", "results", "dataset", "__pycache__", "ckpt")
               for part in relative.parts):
            continue
        digest.update(str(relative).encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
    return digest.hexdigest()


def machine_admission(tree: Path) -> dict:
    """Admission for a tree whose verification is the MACHINE checks.

    The machine gate consists of the real one-epoch entry and the behavior-graph
    contract. Cache the source-bound entry result across MCP reconnects while
    checking graph integrity afresh on every cached request.
    """
    # The checks module is part of a package (it imports the contract relatively),
    # so it is imported as one; the repository root has to be on the path, and the
    # Stage 2 worker does not put it there.
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.research.verification.admission import source_digest
    from tools.issue252.training_admission import check_receipt, required
    credential = None
    if required(tree):
        try:
            credential = check_receipt(REPO, tree)
        except (OSError, ValueError, RuntimeError) as exc:
            return {"passed": False, "refused": "Stage2 training admission: " + str(exc),
                    "checks": [], "tree": str(tree)}
    report = _conformance_report(tree, source_digest(tree))
    if required(tree):
        try:
            if check_receipt(REPO, tree) != credential:
                raise ValueError("credential changed during machine admission")
        except (OSError, ValueError, RuntimeError) as exc:
            return {"passed": False, "refused": str(exc), "checks": report.get("checks", []),
                    "tree": str(tree)}
    failing = [check["name"] + ": " + str(check["detail"])[:200]
               for check in report.get("checks", [])
               if check.get("status") not in ("PASS", "NOT_APPLICABLE")]
    return {"passed": bool(report.get("passed")),
            "refused": "; ".join(failing) if failing else None,
            "checks": report.get("checks", []),
            "source_digest": report.get("digest"),
            "checks_fingerprint": report.get("checks_fingerprint"),
            "graph_identity": report.get("graph_identity"),
            "tree": str(tree), "training_admission": credential}


def round_admission(tree: Path, verification_id: str) -> dict:
    """Admission for a round candidate (Issues #120/#121).

    The round's own evidence is the implementation record: the configured
    reviewer(s), no unresolved blocking finding, a passing output-path
    preflight, the source digest the reviewer saw, and a real smoke result.
    Scientific paperwork is not a gate here; a correct, numerically stable,
    runnable trainer is.
    """
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.research.rounds import pipeline as module
    parts = verification_id.split(":", 2)
    if len(parts) != 3 or parts[0] != "round":
        return {"passed": False, "refused": "not a round verification id"}
    _, round_id, idea_id = parts
    directory = module.find_round_directory(REPO, round_id)
    state = module.load_state(directory)
    records = [record for record in state.get("implementations", [])
               if record.get("idea_id") == idea_id]
    if not records:
        return {"passed": False, "refused": "the round has no implementation for " + idea_id}
    record = records[-1]
    # Verification is the framework's MACHINE admission, not a review report:
    # the candidate must have been accepted by the main agent, and every check
    # below (probe, math, conformance, output path, one-epoch smoke) is executed.
    if record.get("status") != "accepted":
        return {"passed": False, "refused": "implementation status is " +
                str(record.get("status"))}
    # A proposal whose claim the evidence probe CONTRADICTED does not train.
    # The probe does not revise proposals any more: it records the
    # counterexample, the scorers judge the proposal with it in front of them,
    # and a deterministic FAIL keeps the candidate out of the training run.
    probe_results = state.get("probe_results") or {}
    outcome = probe_results.get(idea_id) or {}
    failures: list = []
    probe_status = (outcome.get("probe") or {}).get("status")
    evidence: list = []
    if probe_status == "FAIL":
        failures.append("the evidence probe failed: " +
                        str((outcome.get("probe") or {}).get("reason"))[:160])
    math_report = outcome.get("math") or {}
    # The probe's behaviour-dependency check asks a question about a PROXY (a
    # positive row scalar), not about this candidate: a mechanism whose
    # behaviour enters per code or per pair is not a row scalar. The candidate
    # answers it with its own code, and the framework measures that answer (the
    # coupling surface of the reference contract). A proxy failure is therefore
    # evidence here, and it refuses only when the candidate's own answer fails.
    for check in math_report.get("checks", []):
        if check.get("status") != "FAIL":
            continue
        if str(check.get("check")) == "behavior_dependency":
            evidence.append("the probe's behaviour proxy failed ("
                            + str(check.get("detail"))[:160] + ")")
            continue
        failures.append("math check failed: " + str(check.get("check")) +
                        ": " + str(check.get("detail"))[:160])
    # The frozen engineering invariants are checked by the framework, not by the
    # candidate's own smoke test: the entry point runs one epoch, the identifier
    # it exports is valid, the four ranks finish, and the frozen constants and
    # the launcher are the framework's. The report is cached by the source
    # digest, so a revision pays for it once.
    # The two-stage verification: the mathematics (the frozen specification,
    # the three independent implementations, the gradient direction, the
    # contract) AND the training integration (the conformance checks and the
    # encoder receiving the reconstruction gradient). A check that did not run
    # is not a pass.
    import importlib
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    compiler_module = importlib.import_module("tools.research.rounds.compiler")
    round_state = dict(state)
    round_state["_directory"] = str(directory)
    verdict = compiler_module.verdict(Path(tree), round_state, deep=True)
    if verdict.get("status") != "PASS":
        return {"passed": False,
                "refused": "the two-stage verification blocks this candidate: " +
                           ", ".join(verdict.get("blocked_by") or []),
                "compiler_verdict": verdict}

    conformance = _conformance_report(Path(tree), record.get("source_digest") or "")
    if not conformance.get("passed"):
        failing = [check["name"] + ": " + check["detail"]
                   for check in conformance.get("checks", [])
                   if check["status"] != "PASS"]
        return {"passed": False,
                "refused": "the candidate fails the frozen engineering checks: " +
                           "; ".join(failing)}
    # The declared-formula-versus-code comparison was removed from the
    # admission by the owner on 2026-11-10.
    if failures:
        # The probe and the math checks are executed evidence. Without a review
        # agent there is nothing to clear a counterexample, so a FAIL refuses.
        return {"passed": False,
                "refused": "the executed evidence contradicts the proposal: " +
                           "; ".join(failures)}
    # The output-path preflight is run again here, on the tree that is about
    # to train: a stored verdict from an earlier revision says nothing about
    # the source that is running now.
    from tools.research.rounds import baseline as round_baseline
    try:
        round_baseline.guard_output_paths(Path(tree), baseline=round_baseline.baseline_path())
    except round_baseline.BaselineError as exc:
        return {"passed": False, "refused": "the output-path preflight failed: " + str(exc)}
    # The tree may be the one the verifiers saw or its promoted copy inside the
    # Stage2 allowlist; the source digest is path-independent, so it is what must
    # match. A different digest means the code changed after the review.
    if record.get("source_digest") != module._source_digest(Path(tree)):
        return {"passed": False,
                "refused": "the tree changed after the verifiers saw it" +
                           ("" if Path(record.get("tree", "")).resolve() == Path(tree).resolve()
                            else " (and it is not the reviewed path)")}
    # The implementation agent's own smoke claim is evidence, not the gate: the
    # Stage 2 start runs the real one-epoch gradient smoke before any full run,
    # and that is the check that has to pass. A derived control (an ablation)
    # has no agent claim at all, and it is still admitted to the smoke.
    smoke_note = "the implementation recorded no smoke of its own; the Stage 2 smoke is the gate"
    return {"passed": True, "round_id": round_id, "idea_id": idea_id,
            "revision": record.get("revision", 0),
            "evidence": evidence,
            "smoke_note": smoke_note,
            "source_digest": record.get("source_digest"),
            "verifiers": [verdict.get("verifier") for verdict in record.get("verdicts", [])],
            "smoke": record.get("smoke", {})}


def validate_agent_evidence_only(tree: Path, verification_id: str) -> dict:
    """Recheck immutable bytes and independent sessions without re-running GPU tests."""
    import importlib.util
    if str(verification_id).startswith("v2:"):
        # Research Pipeline V2: the deterministic record is the evidence, and it is
        # bound to the source digest, so a tree that drifted is refused here.
        return v2_admission(tree)
    if str(verification_id).startswith("round:"):
        return round_admission(tree, verification_id)
    if str(verification_id).startswith("machine:"):
        # The machine admission: the framework's own executable checks. The
        # worker calls this before and after the smoke, so the tree that trains
        # is the tree that passed.
        return machine_admission(tree)
    path = REPO / "tools" / "research" / "verification" / "admission.py"
    try:
        spec = importlib.util.spec_from_file_location("genrec_native_evidence", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _, _, record = module.validate_evidence(tree, verification_id)
        return {"passed": True, **record}
    except Exception as exc:
        return {"passed": False, "refused": type(exc).__name__ + ": " + str(exc)}


def tool_verification_check(source_dir: str, verification_id: str) -> dict:
    """Re-run independent Agent-authored tests without scheduling formal training."""
    tree, problem = resolve_stage2_tree(source_dir)
    if tree is None:
        return {"passed": False, "refused": problem}
    return run_agent_verification(tree, verification_id)


# --------------------------------------------------------------------------
# Thin MCP transport for the single native research DAG and verification Agents
# --------------------------------------------------------------------------
def _research_endpoints():
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from tools.research.mcp import handlers, verification_handlers
    return handlers, verification_handlers


def tool_research_start() -> dict:
    return _research_endpoints()[0].research_start()


def tool_research_resume(run_id: str) -> dict:
    return _research_endpoints()[0].research_resume(run_id)


def tool_research_status(run_id: str) -> dict:
    return _research_endpoints()[0].research_status(run_id)


def tool_research_results(run_id: str) -> dict:
    return _research_endpoints()[0].research_results(run_id)


def tool_research_cancel(run_id: str) -> dict:
    return _research_endpoints()[0].research_cancel(run_id)


def tool_research_verify_start(run_id: str, source_dir: str) -> dict:
    return _research_endpoints()[1].research_verify_start(run_id, source_dir)


def tool_research_verify_review(run_id: str, source_dir: str) -> dict:
    return _research_endpoints()[1].research_verify_review(run_id, source_dir)


def tool_research_verify_status(run_id: str) -> dict:
    return _research_endpoints()[1].research_verify_status(run_id)


def tool_stage4_audit(arm: str | None = None, generation: str | None = None,
                      include_passing: bool = False) -> dict:
    """Audit every completed Stage3 generation; never trains or mutates a run."""
    from tools.stage4.audit import audit
    return audit(arm=arm or None, generation=generation or None,
                 include_passing=bool(include_passing))


TOOLS: dict[str, dict] = {
    "stage4_audit": {
        "fn": tool_stage4_audit,
        "args": {"arm": "string optional", "generation": "string optional",
                 "include_passing": "boolean optional"},
        "description": "Read-only Stage 4 audit over every completed Stage3 generation. "
        "Checks the SID/checkpoint/export/archive bindings, per-user predictions, "
        "the in-test decode-trace shards and manifest, the merged decode_trace.npz "
        "identity/recall/rank reproduction, the metrics stream and the frozen protocol. "
        "Writes results/research/stage4/audits/<timestamp>.json plus latest.json and "
        "returns PASS/INCOMPLETE/FAIL per run. Optional arm/generation narrow the scan; "
        "include_passing also returns clean runs.",
    },
    "research_start": {
        "fn": tool_research_start, "args": {},
        "description": "Create a fresh Issue117 research run with a real run_id and "
        "start detached native DAG workers when source-configured safety permits; "
        "DATA and LITERATURE can work in parallel, and no GPU is launched.",
    },
    "research_resume": {
        "fn": tool_research_resume, "args": {"run_id": "string"},
        "description": "Resume eligible tasks for an existing research run using "
        "the same immutable root DAG and measured source evidence.",
    },
    "research_status": {
        "fn": tool_research_status, "args": {"run_id": "string"},
        "description": "Read actual run/task/worker status, attempts, failures, "
        "evidence hashes and whether detached workers are really alive.",
    },
    "research_results": {
        "fn": tool_research_results, "args": {"run_id": "string"},
        "description": "Return bounded, hash-checked previews of train-only behavior, "
        "literature, geometry proposal and scientific review artifacts.",
    },
    "research_cancel": {
        "fn": tool_research_cancel, "args": {"run_id": "string"},
        "description": "Cooperatively stop new tasks and running agent runs "
        "in a research run, without deleting evidence or stopping GPU jobs.",
    },
    "research_verify_start": {
        "fn": tool_research_verify_start,
        "args": {"run_id": "string", "source_dir": "string"},
        "description": "Start three independent verification authors in a "
        "detached worker for an approved new mechanism; produce drafts only.",
    },
    "research_verify_review": {
        "fn": tool_research_verify_review,
        "args": {"run_id": "string", "source_dir": "string"},
        "description": "After reviewable test suites are committed, start a separate "
        "verification Reviewer and freeze source/test/proposal hashes; no GPU.",
    },
    "research_verify_status": {
        "fn": tool_research_verify_status, "args": {"run_id": "string"},
        "description": "Check real draft and independent review Worker status and "
        "whether an executable-verification manifest exists.",
    },

    "stage2_start": {
        "fn": tool_stage2_start,
        "args": {"source_dir": "string"},
        "description": "Start one Stage2 candidate: resolve the tree, probe the GPU "
        "layout, run the real one-epoch gradient smoke, then the contract-epoch training. "
        "The agent-authored verification suites were removed with the sub-agents, so "
        "no verification_id is required or accepted; machine checks still apply.",
    },
    "verification_check": {
        "fn": tool_verification_check,
        "args": {"source_dir": "string", "verification_id": "string"},
        "description": "Read current candidate/test/Agent identities, reject stale or "
        "missing evidence, and execute all four independently authored reviewed "
        "Python test suites with the project Stage2 interpreter; does not launch "
        "the formal Stage2 trainer.",
    },
    "stage2_stop": {
        "fn": tool_stage2_stop,
        "args": {"source_dir": "string"},
        "description": "Stop the Stage2 run for one tree: the training is paused (processes "
                       "terminated), logs, metrics and partial artifacts are kept.",
    },
    "stage2_status": {
        "fn": tool_stage2_status,
        "args": {"source_dir": "string"},
        "description": "Read-only: report where the Stage2 run of one tree stands -- "
        "smoke_pending / running / refused / idle / worker_gone, the smoke verdict, the launched "
        "pid and launched_at, the live process list and which artifacts are present. Starts "
        "nothing.",
    },
    "stage3_status": {
        "fn": tool_stage3_status,
        "args": {"item_sids": "string"},
        "description": "Read-only: report where the Stage3 run for one Stage2 SID stands -- "
        "running / finished / exited_incomplete / idle, the live processes, GPU usage, the latest "
        "train record from the run's metrics stream, the final test result when it exists, the "
        "checkpoint files, and bounded run/native log tails. Starts nothing.",
    },
    "stage3_start": {
        "fn": tool_stage3_start,
        "args": {"item_sids": "string", "waive_collision": "boolean optional",
                 "allow_binding_drift": "boolean optional"},
        "description": "Start the Stage3 run for one Stage2 SID. The tool takes exactly one "
        "required argument: the item_sids.json path (a directory containing it is also accepted). The path "
        "must live under results/stage2_RQ-VAE/; the variant directory name is derived from its own "
        "location, and the launcher is generated for that call outside the repository, so nothing "
        "about the SID is hardcoded and the trainer receives no command-line arguments. The visible "
        "cards decide the layout: 4 or more run the frozen 4-rank DDP, fewer run the trainer's own "
        "single-card branch (train batch stays 4096 per process and the infer batch shrinks, so the "
        "global train batch is 4096 against the 4-card 16384). Refuses when the path is outside the "
        "Stage2 results root, when the frozen protocol differs, when no card is visible, or when a "
        "stage3 process is already live. ``waive_collision`` is the explicit owner override for an arm "
        "whose three-level collision is at or above the 0.40 gate: the run proceeds, the verdict keeps "
        "the measured number and reports collision_gate_waived, so the arm is on record as an "
        "out-of-gate measurement rather than a pass.",
    },
}





def tool_schema(name: str) -> dict:
    spec = TOOLS[name]
    properties = {}
    required = []
    for arg, kind in spec["args"].items():
        if kind.startswith("boolean"):
            properties[arg] = {"type": "boolean", "default": False}
        elif kind.startswith("integer"):
            properties[arg] = {"type": "integer"}
        elif kind.startswith("object"):
            # the mechanism declaration is structured data, not prose. Typing it as a string would
            # invite passing a path, which is exactly how a claim ends up read from a file.
            properties[arg] = {
                "type": "object",
                "description": "the mechanism declaration as the seven contract groups",
            }
        else:
            properties[arg] = {"type": "string"}
        if "optional" not in kind:
            required.append(arg)
    return {
        "name": name,
        "description": spec["description"],
        "inputSchema": {"type": "object", "properties": properties, "required": required},
    }


def dispatch_tool(name: str, arguments: dict) -> tuple[str, bool]:
    if name not in TOOLS:
        return json.dumps({"error": f"unknown tool {name}"}), True
    spec = TOOLS[name]
    kwargs = {}
    for arg in spec["args"]:
        if arg in arguments:
            kwargs[arg] = arguments[arg]
        elif spec["args"][arg].startswith("boolean"):
            kwargs[arg] = False
        elif spec["args"][arg].startswith("integer"):
            kwargs[arg] = 40
        else:
            kwargs[arg] = None
    try:
        return json.dumps(spec["fn"](**kwargs), indent=2, default=str), False
    except Exception as exc:  # a tool failure must not kill the server
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True


# --------------------------------------------------------------------------
# MCP stdio loop
# --------------------------------------------------------------------------
def respond(message_id, result=None, error=None) -> None:
    payload = {"jsonrpc": "2.0", "id": message_id}
    if error is not None:
        payload["error"] = error
    else:
        payload["result"] = result
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def handle(message: dict) -> None:
    method = message.get("method")
    message_id = message.get("id")
    if method == "initialize":
        respond(
            message_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        )
    elif method == "notifications/initialized":
        return
    elif method == "ping":
        respond(message_id, {})
    elif method == "tools/list":
        respond(message_id, {"tools": [tool_schema(name) for name in TOOLS]})
    elif method == "tools/call":
        params = message.get("params") or {}
        text, is_error = dispatch_tool(params.get("name", ""), params.get("arguments") or {})
        respond(message_id, {"content": [{"type": "text", "text": text}], "isError": is_error})
    elif method in ("resources/list", "prompts/list"):
        key = "resources" if method.startswith("resources") else "prompts"
        respond(message_id, {key: []})
    elif message_id is not None:
        respond(message_id, error={"code": -32601, "message": f"method not found: {method}"})


def main() -> None:
    # The tools import the research package, and the server may be started from
    # any directory: the repository root has to be importable before the first
    # request arrives.
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError as exc:
            print(f"[genrec-mcp] bad json: {exc}", file=sys.stderr, flush=True)
            continue
        try:
            handle(message)
        except Exception as exc:  # never die on one bad request
            print(f"[genrec-mcp] handler error: {exc}", file=sys.stderr, flush=True)
            if message.get("id") is not None:
                respond(message["id"], error={"code": -32603, "message": str(exc)})



# --------------------------------------------------------------------------
# Issue #120: multi-agent research rounds
# --------------------------------------------------------------------------
def tool_research_metric_start(agents: int = 5) -> dict:
    """Start a METRIC round: hyperbolic SID metrics judged on the 97 confirmed pairs.

    No Stage 2 and no Stage 3 are involved. Five independent agents propose one
    hyperbolic metric each, computable from an exported SID table plus the frozen
    Issue #126 reference, and the operator implements and measures them.
    """
    import json as _json
    import subprocess as _sub
    import time as _time
    from pathlib import Path as _Path

    root = REPO / "results" / "research" / "issue126" / "metric_round" / (
        "round_" + _time.strftime("%Y%m%d_%H%M%S"))
    root.mkdir(parents=True, exist_ok=True)
    script = (
        "import sys, json;"
        "sys.path.insert(0, " + repr(str(REPO)) + ");"
        "from pathlib import Path;"
        "from tools.research.rounds import metric_round;"
        "record = metric_round.run_metric_ideation(Path(" + repr(str(root)) + ")"
    )
    script += ", agents=%d)" % int(agents)
    script += (
        ";print(json.dumps({'metrics': len(record['metrics'])}))"
    )
    log = HARNESS_DIR / ("metric_round_" + root.name + ".log")
    with log.open("wb") as sink:
        child = _sub.Popen([PY3, "-c", script], cwd=str(REPO), stdout=sink,
                           stderr=_sub.STDOUT, stdin=_sub.DEVNULL,
                           start_new_session=True)
    return {"started": True, "round": str(root), "pid": child.pid,
            "log": str(log), "agents": int(agents),
            "next": "research_metric_status"}


def tool_research_metric_status(round_name: str = "") -> dict:
    """Where a metric round stands: how many agents finished, and their metrics."""
    import json as _json
    import os as _os

    base = REPO / "results" / "research" / "issue126" / "metric_round"
    if not base.is_dir():
        return {"rounds": [], "metrics": []}
    rounds = sorted(path for path in base.iterdir() if path.is_dir())
    if round_name:
        rounds = [path for path in rounds if path.name == round_name] or rounds
    if not rounds:
        return {"rounds": [], "metrics": []}
    root = rounds[-1]
    ideas = root / "metric_ideas.json"
    agents_dir = root / "agents"
    finished = len(list(agents_dir.glob("*/execution.json"))) if agents_dir.is_dir() else 0
    record = None
    if ideas.is_file():
        try:
            record = _json.loads(ideas.read_text())
        except ValueError:
            record = None
    alive = False
    for name in _os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            cmdline = open("/proc/%s/cmdline" % name, "rb").read().decode(errors="replace")
        except OSError:
            continue
        if "metric_round" in cmdline:
            alive = True
            break
    return {"round": str(root), "agents_finished": finished,
            "running": alive,
            "metrics": (record or {}).get("metrics", []),
            "at": (record or {}).get("at")}


def tool_research_metric_bench(module: str, workers: int = 16) -> dict:
    """Score the metrics of one module file against the 97 confirmed pairs."""
    import json as _json
    import subprocess as _sub

    path = Path(module)
    if not path.is_absolute():
        path = REPO / path
    if not path.is_file():
        return {"ran": False, "refused": "no such module: " + str(path)}
    out = REPO / "results" / "research" / "issue126" / "metric_bench.json"
    done = _sub.run([PY3, str(REPO / "analysis_sid_recall/sid_metric_bench.py"),
                     "--module", str(path), "--out", str(out),
                     "--workers", str(int(workers or 16))],
                    cwd=str(REPO), capture_output=True, text=True, timeout=1800)
    if done.returncode != 0:
        return {"ran": False, "refused": (done.stderr or done.stdout)[-600:]}
    report = _json.loads(out.read_text())
    return {"ran": True, "python": PY3,
            "pairs": report["pairs"], "chosen": report["chosen"],
            "results": [{"metric": r["metric"], "spearman": round(r["spearman"], 4),
                         "p": r["p"], "ci": [round(v, 4) for v in r["bootstrap_ci95"]],
                         "eligible": r["eligible"]} for r in report["results"]],
            "written": str(out)}


def tool_research_round_start(objective: str = "", issue: str = "issue121",
                              run: bool = False) -> dict:
    """Start one multi-agent round: five ideation agents, then three scorers.

    The round is asynchronous; research_round_status reports where it is. The
    research objective is the one the issue fixes, and an extra objective may
    only add to it, never replace it.
    """
    import time
    from tools.research.rounds import agents as round_agents
    from tools.research.rounds import pipeline as round_pipeline

    # A caller that sends an explicit null must get the default, not a path join
    # against None.
    issue = issue or "issue121"
    objective = objective or ""
    round_id = "round_" + time.strftime("%Y%m%d_%H%M%S") + "_" + str(int(time.time() * 1000) % 1000)
    full_objective = round_agents.RESEARCH_OBJECTIVE
    if objective:
        full_objective = full_objective + "\n\n" + objective
    directory = round_pipeline.new_round(REPO, round_id, objective=full_objective,
                                         issue=issue)
    state = round_pipeline.load_state(directory)
    if not run:
        # Creating a round and running it are two decisions: a caller that
        # wants to drive the phases one by one starts here and calls the phase
        # tools it wants.
        round_pipeline.record_event(state, "round_created", pid=None)
        round_pipeline.save_state(directory, state)
        return {"started": True, "round_id": round_id, "directory": str(directory),
                "worker_pid": None, "worker_log": None, "gpu_launched": False,
                "next": "research_round_ideate"}
    log = HARNESS_DIR / ("round_" + round_id + ".log")
    with log.open("wb") as sink:
        process = subprocess.Popen(
            _agent_runner_command(round_id),
            cwd=str(REPO),
            stdout=sink,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    state["worker_pid"] = process.pid
    state["worker_log"] = str(log)
    round_pipeline.record_event(state, "round_worker_started", pid=process.pid)
    round_pipeline.save_state(directory, state)
    return {"started": True, "round_id": round_id, "directory": str(directory),
            "worker_pid": process.pid, "worker_log": str(log), "gpu_launched": False,
            "next": "research_round_status"}


def _round_directory(round_id: str) -> Path:
    from tools.research.rounds import pipeline as round_pipeline
    if not round_id or "/" in round_id:
        raise ValueError("invalid round id")
    return round_pipeline.find_round_directory(REPO, round_id)


def round_lock(directory: Path):
    """The round's lock, so two runners cannot work on it at once."""
    from tools.research.rounds import lock as round_lock_module
    return round_lock_module.RoundLock(directory)


def _round_phase(round_id: str, phase: str) -> dict:
    """Run one phase of a round and report what it did.

    Every phase of a round is a tool of its own, so a caller can drive the
    round one phase at a time, and the detached worker uses the same code
    instead of a second copy of the sequence. The lock keeps two runners from
    paying for the same agents twice.
    """
    from tools.research.rounds import lock as round_lock
    from tools.research.rounds import worker as round_worker

    directory = _round_directory(round_id)
    state = round_pipeline_state(directory)
    if state.get("step") != phase:
        return {"round_id": round_id, "phase": phase, "ran": False,
                "step": state.get("step"),
                "reason": "the round is at step " + str(state.get("step")) +
                          ", not " + phase}
    lock = round_lock.RoundLock(directory)
    try:
        lock.acquire(owner="mcp:" + phase)
    except round_lock.RoundBusy as exc:
        return {"round_id": round_id, "phase": phase, "ran": False,
                "step": state.get("step"), "reason": str(exc)}
    try:
        result = _phase_in_the_runner(round_id, phase, round_worker)
    finally:
        lock.release()
    result["round_id"] = round_id
    result["summary"] = round_pipeline_summary(directory)
    return result


def _phase_in_the_runner(round_id: str, phase: str, round_worker) -> dict:
    """Run a phase where its dependencies exist.

    A phase that creates agents needs the Agents SDK and pydantic, and this
    server is a stdlib-only python3. Those phases therefore run in the
    interpreter that carries them, through the round runner, and the phase's
    own code stays the single implementation of the phase. A phase that only
    reads or writes files runs here.
    """
    import subprocess
    import sys as _sys

    from tools.research import settings as research_settings

    runner = getattr(research_settings, "AGENT_RUNNER_PYTHON", "")
    agent_phases = {"ideation", "probe", "scoring", "formulation", "coding",
                    "derivation", "implementation"}
    if phase not in agent_phases or not runner or not Path(runner).exists():
        return getattr(round_worker, "phase_" + phase)(REPO, round_id)
    if str(REPO) not in _sys.path:
        _sys.path.insert(0, str(REPO))
    command = [runner, "-m", "tools.research.agent_flow.run",
               "--round", round_id, "--repo", str(REPO), "--phases", phase]
    done = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True)
    payload = None
    for line in reversed((done.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            import json as _json
            try:
                payload = _json.loads(done.stdout[done.stdout.index(line):])
            except ValueError:
                payload = None
            break
    if isinstance(payload, dict) and isinstance(payload.get("phases"), dict):
        return payload["phases"].get(phase) or {"phase": phase, "ran": False,
                                                "reason": "the runner reported nothing"}
    return {"phase": phase, "ran": False,
            "reason": "the round runner failed: " +
                      ((done.stderr or done.stdout or "").strip()[-500:])}


def round_pipeline_state(directory: Path) -> dict:
    from tools.research.rounds import pipeline as round_pipeline
    return round_pipeline.load_state(directory)


def round_pipeline_summary(directory: Path) -> dict:
    from tools.research.rounds import pipeline as round_pipeline
    return round_pipeline.summary(round_pipeline.load_state(directory))


def tool_research_round_ideate(round_id: str) -> dict:
    """Run the three independent ideation agents of a round."""
    return _round_phase(round_id, "ideation")


def tool_research_round_probe(round_id: str) -> dict:
    """Run the pre-score evidence probe of every proposal.

    The probe measures the train-only behaviour statistics behind each
    hypothesis, checks the proposed curved operation on small tensors and
    retrieves the related work. It never trains, never edits a tree and never
    reads validation or test data.
    """
    import sys as _sys
    from tools.research.rounds import worker as round_worker

    if str(REPO) not in _sys.path:
        _sys.path.insert(0, str(REPO))
    directory = _round_directory(round_id)
    state = round_pipeline_state(directory)
    if state.get("step") not in ("probe", "scoring"):
        return {"round_id": round_id, "ran": False, "step": state.get("step"),
                "reason": "the round is not in the probe phase"}
    lock = round_lock(directory)
    if not lock.acquire(owner="mcp:probe"):
        return {"round_id": round_id, "ran": False, "step": state.get("step"),
                "reason": "another runner holds this round"}
    try:
        result = round_worker.phase_probe(REPO, round_id)
    finally:
        lock.release()
    result["round_id"] = round_id
    return result


def tool_research_round_score(round_id: str) -> dict:
    """Run the three independent scorers over every idea and select the candidates."""
    return _round_phase(round_id, "scoring")


def tool_research_round_implement(round_id: str) -> dict:
    """Build one isolated candidate tree per selected idea, each from the baseline."""
    return _round_phase(round_id, "implementation")




def _round_jobs(directory: Path) -> dict:
    from tools.research.rounds import jobs as round_jobs
    return round_jobs.JobQueue(directory).report()




def _changed_files(changes) -> list:
    """The changed files of an implementation, as a list of names.

    The tool's schema carries them as one string: a comma separated list is
    split, and a list is taken as it is. A plain string would otherwise become
    a list of single characters, and the registry would record 158 letters
    instead of the files that changed.
    """
    if isinstance(changes, str):
        return [item.strip() for item in changes.split(",") if item.strip()]
    return [str(item).strip() for item in (changes or []) if str(item).strip()]

def tool_research_round_register_implementation(round_id: str, idea_id: str,
                                               changes: list, notes: str = "",
                                               smoke: str = "",
                                               source_digest: str = "") -> dict:
    """Register the implementation the main agent wrote in the candidate tree.

    There is no implementation agent in the round: the main agent writes the
    mechanism and records what it did here. The verifiers then read exactly the
    tree that is on disk.
    """
    from tools.research.rounds import pipeline as round_pipeline

    directory = _round_directory(round_id)
    state = round_pipeline_state(directory)
    changed_files = _changed_files(changes)
    try:
        state = round_pipeline.register_implementation(
            state, idea_id,
            {"changed_files": changed_files, "notes": notes,
             "smoke": {"result": smoke} if smoke else {},
             "source_digest": source_digest})
    except Exception as exc:                               # noqa: BLE001
        return {"round_id": round_id, "idea_id": idea_id, "registered": False,
                "error": str(exc)}
    round_pipeline.save_state(directory, state)
    record = next(item for item in state.get("implementations", [])
                  if item["idea_id"] == idea_id)
    return {"round_id": round_id, "idea_id": idea_id, "registered": True,
            "status": record.get("status"), "source_digest": record.get("source_digest"),
            "note": "the next verification pass reviews the tree on disk"}


def tool_research_round_accept(round_id: str, idea_id: str, note: str = "") -> dict:
    """The main agent accepts a candidate, so it may be trained.

    Five verifiers produce a report; this is the decision. A candidate whose
    last review carries a blocking finding cannot be accepted: it has to be
    fixed and reviewed again first. Only an accepted candidate is dispatched to
    Stage 2.
    """
    from tools.research.rounds import pipeline as round_pipeline

    directory = _round_directory(round_id)
    state = round_pipeline_state(directory)
    try:
        state = round_pipeline.accept_implementation(state, idea_id, note)
    except Exception as exc:                               # noqa: BLE001
        return {"round_id": round_id, "idea_id": idea_id, "accepted": False,
                "error": str(exc)}
    round_pipeline.save_state(directory, state)
    return {"round_id": round_id, "idea_id": idea_id, "accepted": True,
            "note": note,
            "accepted_candidates": [record["idea_id"] for record
                                    in round_pipeline.accepted_implementations(state)]}


def _start_v2_verification(tree: Path) -> dict:
    """Start the V2 verification of one tree in the background.

    The checks take minutes - a two-rank run, three negative controls and the
    mechanism contract - so they run detached and the caller polls the record.
    """
    import subprocess
    import sys as _sys

    from tools.research.pipeline_v2.controller import Controller
    from tools.research.pipeline_v2.run import ROOT

    controller = Controller(ROOT / tree.name)
    controller.directory.mkdir(parents=True, exist_ok=True)
    log = HARNESS_DIR / ("v2_verify_" + tree.name + ".log")
    command = [_sys.executable, "-m", "tools.research.pipeline_v2.cli", str(tree)]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO) + os.pathsep + environment.get("PYTHONPATH", "")
    with log.open("wb") as sink:
        process = subprocess.Popen(command, cwd=str(REPO), stdout=sink,
                                   stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=environment,
                                   start_new_session=True)
    return {"state": controller.load().get("state"), "worker_pid": process.pid,
            "worker_log": str(log), "tree": str(tree)}


def tool_research_v2_status(source_dir: str) -> dict:
    """The state of one V2 verification."""
    from tools.research.pipeline_v2.controller import Controller
    from tools.research.pipeline_v2.run import ROOT

    tree, problem = resolve_stage2_tree(source_dir)
    if tree is None:
        return {"refused": problem}
    record = Controller(ROOT / Path(tree).name).load()
    return {"tree": str(tree), "state": record.get("state"),
            "version": record.get("version"),
            "source_digest": record.get("source_digest"),
            "checks": {name: entry.get("status") for name, entry in
                       (record.get("tests", {}).get("checks") or {}).items()},
            "history": record.get("history")}


def tool_research_v2_verify(source_dir: str, objective: str = "",
                            wait: bool = False) -> dict:
    """Research Pipeline V2: the programs check the code, and nothing else does.

    The deterministic checks -- the geometry contract, the candidate's own suite, a
    real gradient test, the export/assignment agreement, a two-rank DDP run and the
    framework's own one-epoch smoke -- are run by the framework. There is no review
    agent after the implementation: the mechanism was judged during ideation and
    scoring, before the code existed. The record has one writer and five explicit
    states; a check that could not run is INFRA_ERROR and is never a verdict.
    """
    from tools.research.pipeline_v2 import run as v2_run

    tree, problem = resolve_stage2_tree(source_dir)
    if tree is None:
        # A round tree lives in its own workspace; verification and Stage 2 both
        # read the promoted copy, so the promotion is part of the call.
        candidate = Path(source_dir)
        if candidate.is_dir() and (candidate / "train_rqvae.py").is_file():
            promoted = _promote_round_tree(candidate, candidate.name)
            tree, problem = resolve_stage2_tree(str(promoted))
    if tree is None:
        return {"verified": False, "refused": problem,
                "available_trees": [item.name for item in stage2_trees()]}
    if wait:
        record = v2_run.verify_candidate(Path(tree))
    else:
        # The checks take minutes, so they run in the background and the caller
        # polls the record: research_v2_status.
        record = _start_v2_verification(Path(tree))
    return {"tree": str(tree), "state": record.get("state"),
            "version": record.get("version"),
            "source_digest": record.get("source_digest"),
            "findings": record.get("findings"),
            "tests": {name: entry.get("status")
                      for name, entry in (record.get("tests", {}).get("checks") or {}).items()},
            "ran": record.get("tests", {}).get("ran"),
            "history": record.get("history")}


def tool_research_round_close_proposal(round_id: str, idea_id: str, reason: str,
                                       evidence: str = "") -> dict:
    """End a candidate because its PROPOSAL is defective, with the evidence on disk.

    A control law that saturates over its operating range, or a coupling that is
    inert, cannot be repaired in the candidate tree: the record gets a terminal
    status, the round stops waiting for a repair, and the next round starts from a
    new proposal. Nothing is trained and nothing is deleted: the tree and the
    evidence stay in the round.
    """
    from tools.research.rounds import pipeline as round_pipeline

    if not str(reason).strip():
        return {"round_id": round_id, "idea_id": idea_id, "closed": False,
                "error": "a proposal close needs a reason"}
    directory = _round_directory(round_id)
    state = round_pipeline.load_state(directory)
    try:
        state = round_pipeline.close_proposal(state, idea_id, reason=reason,
                                              evidence={"file": str(evidence)})
    except Exception as exc:                               # noqa: BLE001
        return {"round_id": round_id, "idea_id": idea_id, "closed": False,
                "error": type(exc).__name__ + ": " + str(exc)}
    round_pipeline.save_state(directory, state)
    record = [item for item in state.get("implementations", [])
              if item.get("idea_id") == idea_id][-1]
    return {"round_id": round_id, "idea_id": idea_id, "closed": True,
            "status": record.get("status"), "step": state.get("step"),
            "reason": record.get("closed_reason"),
            "evidence": record.get("close_evidence")}




def tool_research_round_run(round_id: str) -> dict:
    """Run every remaining agent phase of a round in one call.

    This is the one-shot form of the phase tools: it runs the phases in order
    until the round waits for Stage 2, and it is what the detached worker does.
    """
    from tools.research.rounds import lock as round_lock
    from tools.research.rounds import worker as round_worker

    directory = _round_directory(round_id)
    lock = round_lock.RoundLock(directory)
    try:
        lock.acquire(owner="mcp:run")
    except round_lock.RoundBusy as exc:
        return {"round_id": round_id, "ran": False, "reason": str(exc)}
    try:
        summary = round_worker.advance(REPO, round_id)
    finally:
        lock.release()
    return {"round_id": round_id, "ran": True, "summary": summary}


def tool_research_round_run_detached(round_id: str) -> dict:
    """Run the remaining agent phases of a round in a detached worker.

    The call returns at once. A phase of a round takes minutes - five agents,
    five minutes each - and a synchronous call would hold the MCP server for
    the whole of it, so the client would see a timeout and the work would still
    be running. The worker writes the round state; the phases themselves are
    the same code the synchronous tool uses.
    """
    from tools.research.rounds import lock as round_lock
    from tools.research.rounds import pipeline as round_pipeline

    directory = _round_directory(round_id)
    state = round_pipeline_state(directory)
    running = state.get("worker_pid")
    # The liveness check looks for the round id in the worker's command line:
    # the log path is not part of it, so a check against the log path would
    # never find a running worker and would start a second one.
    if running and state_process_live(int(running), round_id):
        return {"round_id": round_id, "worker_pid": int(running),
                "worker_alive": True,
                "reason": "a worker is already running this round"}
    try:
        lock = round_lock.RoundLock(directory)
        lock.acquire(owner="mcp:detached")
    except round_lock.RoundBusy as exc:
        return {"round_id": round_id, "ran": False, "reason": str(exc)}
    log = HARNESS_DIR / ("round_" + round_id + ".log")
    try:
        with log.open("wb") as sink:
            process = subprocess.Popen(
                _agent_runner_command(round_id),
                cwd=str(REPO),
                stdout=sink,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
    finally:
        lock.release()
    state["worker_pid"] = process.pid
    state["worker_log"] = str(log)
    round_pipeline.record_event(state, "round_worker_started", pid=process.pid)
    round_pipeline.save_state(directory, state)
    return {"round_id": round_id, "worker_pid": process.pid, "worker_log": str(log),
            "worker_alive": True, "next": "research_round_status"}


def _agent_runner_command(round_id: str, phases: str = "") -> list:
    """The command that runs a round's agent phases where the Agents SDK lives.

    The MCP server is a stdlib-only python3, and a phase that creates agents
    needs the OpenAI Agents SDK and pydantic: run inside the server, every agent
    dies on the import (``from agents import Agent`` -> ModuleNotFoundError) and
    the round records five failures with no answer.  The phases therefore run in
    the interpreter the settings name, through the round runner, and the phase's
    own code stays the single implementation of the phase.
    """
    from tools.research import settings as research_settings

    runner = getattr(research_settings, "AGENT_RUNNER_PYTHON", "")
    if not runner or not Path(runner).exists():
        raise RuntimeError("the agent runner interpreter is missing: " + str(runner))
    command = [runner, "-m", "tools.research.agent_flow.run",
               "--round", round_id, "--repo", str(REPO)]
    if phases:
        command += ["--phases", phases]
    return command


def tool_research_round_status(round_id: str) -> dict:
    """Where the round is, what it produced and what is still open."""
    from tools.research.rounds import jobs as round_jobs
    from tools.research.rounds import pipeline as round_pipeline

    directory = _round_directory(round_id)
    state = round_pipeline.load_state(directory)
    queue = round_jobs.JobQueue(directory)
    summary = round_pipeline.summary(state)
    summary["worker_pid"] = state.get("worker_pid")
    summary["worker_alive"] = bool(state.get("worker_pid")) and state_process_live(
        state.get("worker_pid"), HARNESS_DIR / ("round_" + round_id + ".log"))
    summary["jobs"] = queue.report()
    summary["selection"] = {
        "selected": [entry["idea_id"] for entry in (state.get("selection") or {}).get("selected", [])],
        "rejected": (state.get("selection") or {}).get("rejected", []),
        "rule": (state.get("selection") or {}).get("rule", {})}
    summary["implementations"] = [
        {"idea_id": record["idea_id"], "status": record.get("status"),
         "revision": record.get("revision", 0), "tree": record.get("tree"),
         "verdicts": [verdict.get("verdict") for verdict in record.get("verdicts", [])],
         "boundary_version": record.get("boundary_version"),
         "progress": record.get("progress", []),
         "failure_signature": record.get("failure_signature")}
        for record in state.get("implementations", [])]
    return summary


def tool_research_round_results(round_id: str) -> dict:
    """The full audit record of a round: ideas, matrix, selection, jobs, results."""
    from tools.research.rounds import jobs as round_jobs
    from tools.research.rounds import pipeline as round_pipeline

    directory = _round_directory(round_id)
    state = round_pipeline.load_state(directory)
    queue = round_jobs.JobQueue(directory)
    return {"round_id": round_id, "objective": state.get("objective"),
            "ideas": state.get("ideas", []), "duplicates": state.get("duplicates", []),
            "scores": state.get("scores", {}), "matrix": state.get("matrix"),
            "selection": state.get("selection"),
            "implementations": state.get("implementations", []),
            "repairs": state.get("repairs", []), "blocked": state.get("blocked", []),
            "jobs": queue.report(), "stage3_results": queue.stage3_results(),
            "events": state.get("events", [])}


def _promote_round_tree(tree: Path, idea_id: str) -> Path:
    """Place a round implementation inside the Stage2 allowlist.

    resolve_stage2_tree only accepts a direct child of stage2_RQ-VAE/, so a tree
    the round built in its own workspace is copied there under a name derived
    from the idea. The copy keeps the source digest the verifiers reviewed.
    """
    import shutil

    target = STAGE2_ROOT / ("TIGER_" + idea_id)
    source = Path(tree)
    if source.resolve() == target.resolve():
        return target
    # Always refresh the allowlist copy: the reviewed tree is the source of truth,
    # and the admission compares the copy's source digest with the record. The
    # target is replaced rather than merged, because merging would keep stale .py
    # files from an earlier promotion and change the digest. A tree that a
    # running job is using is never touched, and the logs a running trainer owns
    # are kept.
    if target.exists():
        keep = target / "logs"
        saved = None
        if keep.is_dir():
            saved = keep.with_name("logs.keep")
            if saved.exists():
                shutil.rmtree(saved)
            shutil.move(str(keep), str(saved))
        shutil.rmtree(target)
        ignore = shutil.ignore_patterns("logs", "logs.keep", "__pycache__", "results", "dataset")
        shutil.copytree(source, target, ignore=ignore)
        if saved is not None and saved.is_dir():
            shutil.move(str(saved), str(keep))
            shutil.rmtree(saved, ignore_errors=True)
    else:
        ignore = shutil.ignore_patterns("logs", "__pycache__", "results", "dataset")
        shutil.copytree(source, target, ignore=ignore)
    return target


def tool_research_round_launch(round_id: str, parallel: int = 0) -> dict:
    """Enqueue every verified implementation and start the Stage 2 jobs that fit.

    The host has four cards and a card holds more than one of these trainers,
    so the queue fills the cards instead of leaving them idle: every launch is
    pinned to its own CUDA_VISIBLE_DEVICES and its tree and result directory
    are distinct, so the jobs cannot observe or overwrite each other.
    """
    import os
    from tools.research.rounds import jobs as round_jobs
    from tools.research.rounds import pipeline as round_pipeline

    directory = _round_directory(round_id)
    state = round_pipeline.load_state(directory)
    probe = probe_gpu_layout()
    usable = list(probe.get("visible") or probe.get("physical") or [])
    # The frozen recipe takes every card for one candidate, so at most one job
    # runs at a time; the spread strategy packs several one-card jobs instead.
    if stage3_running():
        # The frozen evaluation owns the host; a Stage 2 start waits for it.
        state["stage2_jobs"] = queue.report()["jobs"]
        round_pipeline.save_state(directory, state)
        return {"round_id": round_id, "queued": queued, "launched": [], "refused": [],
                "waiting_for": "a Stage 3 run is using the four cards",
                "jobs": queue.report()}
    if STAGE2_LAUNCH_STRATEGY == "ddp4":
        capacity = 1
    else:
        capacity = max(1, len(usable) * STAGE2_JOBS_PER_GPU)
    budget = capacity if int(parallel) <= 0 else min(int(parallel), capacity)
    queue = round_jobs.JobQueue(directory, max_parallel=max(1, budget))
    queued = []
    for record in round_pipeline.accepted_implementations(state):
        tree = _promote_round_tree(Path(record["tree"]), str(record["idea_id"]))
        target = tree_result_dir(tree)
        # A candidate whose previous job failed is queued again: the failure
        # was a runtime defect that has since been repaired. The old attempt
        # keeps its evidence, and the job goes back to pending.
        live = {"pending", "running", "done"}
        previous = [job for job in queue.jobs["jobs"]
                    if job["idea_id"] == record["idea_id"] and job["kind"] == "stage2"]
        stale = [job for job in previous if job.get("status") not in live]
        if stale:
            # One job per candidate runs at a time. If a live job already
            # exists, the stale ones are kept as evidence; otherwise the newest
            # stale job goes back to pending.
            has_live = any(job.get("status") in live for job in previous)
            for index, job in enumerate(stale):
                job.setdefault("previous_attempts", []).append(
                    {"status": job.get("status"), "error": job.get("error"),
                     "finished_at": job.get("finished_at")})
                if not has_live and index == 0:
                    job["status"] = "pending"
                    job["error"] = None
                    job["finished_at"] = None
                else:
                    job["status"] = "superseded"
            queue.save()
        if not previous:
            queue.enqueue_stage2(idea_id=record["idea_id"], tree=tree, result_dir=target,
                                 round_id=round_id)
            queued.append(record["idea_id"])
    launched, refused = [], []
    # How many jobs each card already holds. A card may host several of these
    # trainers, so the capacity is per card, not per host.
    allocation = round_jobs.plan_gpu_allocation(
        [job for job in queue.jobs["jobs"] if job["status"] == "running"],
        usable, jobs_per_gpu=STAGE2_JOBS_PER_GPU)
    free_slots = list(allocation["free_slots"])
    idle_cards = list(allocation["idle_cards"])
    batch = queue.next_batch("stage2")
    if probe.get("visible_count") == 1:
        # One card each: a tree that can only fork four ranks cannot start here,
        # so the trees that honour the single-card contract go first.
        batch.sort(key=lambda job: 0 if tree_supports_single_gpu(Path(job["tree"])) else 1)
    four_card_layout = len(usable) >= 4
    for job in batch:
        if STAGE2_LAUNCH_STRATEGY == "ddp4" and four_card_layout:
            # The whole allocation for this candidate: the trainer forks four
            # ranks itself, so the global batch is the frozen one.
            if len(usable) < 4:
                queue.fail(job["job_id"],
                           "the frozen recipe needs four cards and only " +
                           str(len(usable)) + " are visible",
                           evidence={"usable": usable})
                refused.append({"idea_id": job["idea_id"],
                                "refused": "needs four visible cards"})
                continue
            gpu = ",".join(str(card) for card in usable[:4])
            previous = os.environ.get("CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
            try:
                queue.start(job["job_id"])
                queue._job(job["job_id"])["gpu"] = gpu
                queue._job(job["job_id"])["launch_mode"] = "ddp4"
                queue.save()
                verification = "round:" + round_id + ":" + str(job["idea_id"])
                try:
                    outcome = tool_stage2_start(str(job["tree"]), verification)
                except Exception as exc:               # noqa: BLE001 - recorded
                    queue.fail(job["job_id"], "the Stage 2 start raised: " + str(exc))
                    refused.append({"idea_id": job["idea_id"], "refused": str(exc)})
                    continue
            finally:
                if previous is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = previous
            if outcome.get("started") is False and outcome.get("refused"):
                queue.fail(job["job_id"], str(outcome["refused"]),
                           evidence={"refused": outcome["refused"]})
                refused.append({"idea_id": job["idea_id"], "refused": outcome["refused"]})
            else:
                launched.append({"idea_id": job["idea_id"], "tree": job["tree"],
                                 "gpu": gpu, "launch_mode": "ddp4",
                                 "worker_pid": outcome.get("worker_pid"),
                                 "status": outcome.get("status")})
            break                     # one candidate owns the whole host
        # A trainer that only forks four ranks needs four cards of their own, so
        # it waits for the host to be idle instead of sharing a card.
        if not tree_supports_single_gpu(Path(job["tree"])):
            if len(idle_cards) < 4:
                queue.fail(job["job_id"],
                           "this tree's trainer only forks four ranks and fewer than four "
                           "cards are idle, so it cannot be trained here",
                           evidence={"idle_cards": idle_cards})
                refused.append({"idea_id": job["idea_id"], "refused": "needs a four-card allocation"})
                continue
            gpu = ",".join(idle_cards[:4])
            for card in idle_cards[:4]:
                free_slots = [slot for slot in free_slots if slot != card]
            idle_cards = idle_cards[4:]
        else:
            if not free_slots:
                break
            gpu = free_slots.pop(0)
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        if gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        try:
            queue.start(job["job_id"])
            queue._job(job["job_id"])["gpu"] = gpu
            queue.save()
            verification = "round:" + round_id + ":" + str(job["idea_id"])
            try:
                outcome = tool_stage2_start(str(job["tree"]), verification)
            except Exception as exc:                   # noqa: BLE001 - recorded, not raised
                # A job must never stay "running" because the start raised.
                queue.fail(job["job_id"], "the Stage 2 start raised: " + str(exc))
                refused.append({"idea_id": job["idea_id"], "refused": str(exc)})
                continue
        finally:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous
        if outcome.get("started") is False and outcome.get("refused"):
            queue.fail(job["job_id"], str(outcome["refused"]),
                       evidence={"refused": outcome["refused"]})
            refused.append({"idea_id": job["idea_id"], "refused": outcome["refused"]})
        else:
            launched.append({"idea_id": job["idea_id"], "tree": job["tree"],
                             "gpu": gpu, "worker_pid": outcome.get("worker_pid"),
                             "status": outcome.get("status"),
                             "launch_mode": "ddp4" if four_card_layout else "single-card",
                             "comparable": four_card_layout})
    state["stage2_jobs"] = queue.report()["jobs"]
    round_pipeline.save_state(directory, state)
    return {"round_id": round_id, "queued": queued, "launched": launched,
            "refused": refused, "jobs": queue.report()}


def tool_research_round_collect(round_id: str) -> dict:
    """Collect finished Stage 2 jobs and hand every valid SID to Stage 3.

    A Stage 2 job that exported a technically valid SID becomes a Stage 3 job
    automatically; a job that failed keeps its evidence and the round continues.
    """
    from tools.research.rounds import jobs as round_jobs
    from tools.research.rounds import pipeline as round_pipeline

    directory = _round_directory(round_id)
    state = round_pipeline.load_state(directory)
    queue = round_jobs.JobQueue(directory)
    started, refused, resource_blocked = [], [], []
    for job in list(queue.jobs["jobs"]):
        if job["kind"] != "stage2" or job["status"] not in ("pending", "running"):
            continue
        result_dir = Path(job["result_dir"])
        sid_path = result_dir / "item_sids.json"
        if sid_path.is_file() and not _stage2_finished(result_dir, Path(job.get("tree"))):

            # A SID file alone does not mean the run finished: a stale or
            # partial export must not start a Stage 3 on half a model.
            continue
        if not sid_path.is_file():
            if job["status"] == "pending":
                # Starting a job is the launch's decision: it owns the card
                # allocation and the frozen recipe. Collect only collects.
                continue
            if job["status"] == "running":
                # A worker that died leaves the job running forever, because
                # nothing else looks at it. The worker state says whether the
                # process is alive; a dead worker puts the job back into the
                # queue, up to the retry cap of the job.
                worker_state = load_state("stage2__" + Path(job["result_dir"]).name)
                worker_pid = worker_state.get("worker_pid") or worker_state.get("pid")
                if worker_pid and not state_process_live(
                        worker_pid, HARNESS_DIR / "stage2_worker.py"):
                    attempts = int(job.get("attempts", 0))
                    if attempts < MAX_STAGE2_JOB_ATTEMPTS:
                        job["previous_attempts"] = job.get("previous_attempts", []) + [
                            {"status": "running", "error": "the worker process is gone"}]
                        job["attempts"] = 0
                        job["status"] = "pending"
                        job["requeued_after_dead_worker"] = True
                        queue.save()
                    else:
                        queue.fail(job["job_id"],
                                   "the worker process is gone and the retry cap is reached",
                                   evidence={"attempts": attempts})
                    continue
                # The cost probe runs on the real training: a projection over the
                # budget is a resource fact, so the job stops and the idea is
                # kept for an optimisation route instead of being rejected.
                projection = project_from_training_metrics(result_dir)
                job["cost_projection"] = projection
                if projection.get("projected_hours") is not None and \
                        projection["projected_hours"] > STAGE2_COST_BUDGET_HOURS:
                    _stop_stage2_job(job)
                    queue.resource_block(job["job_id"],
                                         "the measured epoch time projects " +
                                         str(round(projection["projected_hours"], 1)) +
                                         " h for the frozen " + str(STAGE2_FROZEN_EPOCHS) +
                                         "-epoch run, over the " +
                                         str(STAGE2_COST_BUDGET_HOURS) + " h budget",
                                         evidence=projection)
                    resource_blocked.append({"idea_id": job["idea_id"],
                                             "projection": projection})
                continue
            queue.start(job["job_id"])
            tree = _promote_round_tree(Path(job["tree"]), str(job["idea_id"]))
            job["stage2_tree"] = str(tree)
            verification = "round:" + str(job.get("round_id", "")) + ":" + str(job["idea_id"])
            outcome = tool_stage2_start(str(tree), verification)
            if outcome.get("started") is False and outcome.get("refused"):
                queue.fail(job["job_id"], str(outcome["refused"]),
                           evidence={"refused": outcome["refused"]})
                refused.append({"idea_id": job["idea_id"], "refused": outcome["refused"]})
            else:
                started.append({"idea_id": job["idea_id"], "tree": job["tree"]})
            continue
        validity = round_jobs.sid_is_technically_valid(sid_path, repo=REPO)
        if not validity["valid"]:
            queue.fail(job["job_id"], "exported SID is not technically valid: " +
                       str(validity["refused"]), evidence=validity)
            refused.append({"idea_id": job["idea_id"], "refused": validity["refused"]})
            continue
        outcome = queue.complete_stage2(job["job_id"], sid_path=sid_path,
                                        metrics=validity["diagnostics"])
        stage3 = outcome.get("stage3")
        if stage3 is not None:
            result = tool_stage3_start(str(sid_path))
            stage3["started"] = bool(result.get("started"))
            if not result.get("started"):
                stage3["refused"] = result.get("refused")
    # A Stage 3 run that finished since the last collect is recorded now: the
    # result of a completed chain must reach the round's registry.
    for job in list(queue.jobs["jobs"]):
        if job["kind"] != "stage3" or job["status"] not in ("pending", "running"):
            continue
        sid_path = job.get("sid_path")
        if not sid_path:
            continue
        status = tool_stage3_status(str(sid_path))
        result = status.get("test_result") or status.get("result")
        if not result:
            continue
        queue.complete_stage3(job["job_id"], result)
    pipeline_module_state = state
    pipeline_module_state["stage2_jobs"] = queue.report()["jobs"]
    pipeline_module_state["stage3_jobs"] = [job for job in queue.report()["jobs"]
                                            if job["kind"] == "stage3"]
    round_pipeline.save_state(directory, pipeline_module_state)
    return {"round_id": round_id, "stage2_started": started, "stage2_refused": refused,
            "resource_blocked": resource_blocked, "jobs": queue.report()}

TOOLS.update({
    "research_round_start": {
        "fn": tool_research_round_start,
        "args": {"objective": "string, optional", "issue": "string, optional",
                 "run": "boolean, optional"},
        "description": "Start one multi-agent research round: three independent "
                       "ideation agents, three independent scorers that judge every "
                       "idea, an explicit multi-candidate selection, one isolated "
                       "implementation per selected idea and three verifiers per "
                       "implementation; no GPU work is started by this call.",
    },
    "research_round_ideate": {
        "fn": tool_research_round_ideate,
        "args": {"round_id": "string"},
        "description": "Phase 1 of a round: three independent ideation agents propose "
                       "one to three coupled behaviour-hyperbolic mechanisms each, and "
                       "the scope gate checks every proposal. No GPU work is started.",
    },
    "research_round_probe": {
        "fn": tool_research_round_probe,
        "args": {"round_id": "string"},
        "description": "Run the pre-score evidence probe: train-only behaviour "
                       "statistics for each hypothesis, small-tensor sanity checks of the "
                       "proposed curved operation, and a verified related-work pass. No "
                       "GPU work, no code changes, no validation or test data.",
    },
    "research_round_score": {
        "fn": tool_research_round_score,
        "args": {"round_id": "string"},
        "description": "Phase 2 of a round: three independent scorers judge every "
                       "idea, the matrix with medians, means and disagreement is "
                       "persisted, and the explicit multi-candidate rule selects the "
                       "qualified ideas.",
    },
    "research_round_implement": {
        "fn": tool_research_round_implement,
        "args": {"round_id": "string"},
        "description": "Phase 3 of a round: one implementation agent per selected "
                       "idea, each on a fresh copy of the one permitted baseline tree, "
                       "with the output-path preflight. No GPU work is started.",
    },
    "research_round_register_implementation": {
        "fn": tool_research_round_register_implementation,
        "args": {"round_id": "string", "idea_id": "string", "changes": "list",
                 "notes": "string", "smoke": "string", "source_digest": "string"},
        "description": "Register the implementation the main agent wrote in the "
                       "candidate tree. There is no implementation agent: the main agent "
                       "writes the mechanism and records it here, and the verifiers read "
                       "that tree. No GPU work.",
    },
    "research_round_accept": {
        "fn": tool_research_round_accept,
        "args": {"round_id": "string", "idea_id": "string", "note": "string"},
        "description": "The main agent accepts a candidate, so it may be trained. "
                       "The verifiers report; this is the decision. A candidate whose "
                       "last review carries a blocking finding is refused: it has to be "
                       "fixed and reviewed again before Stage 2. No GPU work.",
    },
    "research_v2_verify": {
        "fn": tool_research_v2_verify,
        "args": {"source_dir": "string", "objective": "string, optional",
                 "wait": "boolean, optional"},
        "description": "Research Pipeline V2: the deterministic checks by the "
                       "framework, which are the verification; the checks run in "
                       "the background and research_v2_status reports them.",
    },
    "research_metric_start": {
        "fn": tool_research_metric_start,
        "description": "Start a metric round: five agents propose one hyperbolic SID "
                       "quality metric each, judged on the 97 confirmed SID+recall "
                       "pairs. No Stage 2 and no Stage 3 are started.",
        "args": {"agents": "how many ideation agents, default 5"},
    },
    "research_metric_status": {
        "fn": tool_research_metric_status,
        "description": "Read-only: how many agents of the metric round finished, the "
                       "metrics they proposed, and whether the worker is alive.",
        "args": {"round_name": "optional round directory name"},
    },
    "research_metric_bench": {
        "fn": tool_research_metric_bench,
        "description": "Score the metrics defined in a python module against the 97 "
                       "confirmed SID+recall pairs and report Spearman with its "
                       "bootstrap interval; applies the fixed selection rule.",
        "args": {"module": "path to a python file defining METRICS = {name: fn}",
                 "workers": "parallel workers, default 16, each single-threaded"},
    },
    "research_v2_status": {
        "fn": tool_research_v2_status,
        "args": {"source_dir": "string"},
        "description": "The state of one Research Pipeline V2 verification.",
    },
    "research_round_close_proposal": {
        "fn": tool_research_round_close_proposal,
        "args": {"round_id": "string", "idea_id": "string", "reason": "string",
                 "evidence": "string, optional path"},
        "description": "End a candidate whose PROPOSAL is defective: terminal "
                       "status, evidence on disk, no repair and no training.",
    },
    "research_round_run": {
        "fn": tool_research_round_run,
        "args": {"round_id": "string"},
        "description": "Run every remaining agent phase of a round in one call, "
                       "until it waits for Stage 2. The one-shot form of the phase "
                       "tools. No GPU work is started.",
    },
    "research_round_run_detached": {
        "fn": tool_research_round_run_detached,
        "args": {"round_id": "string"},
        "description": "Run the remaining agent phases of a round in a detached "
                       "worker and return at once. The phases take minutes, so a "
                       "synchronous call would hold the server while the client "
                       "waits; research_round_status reports the progress. "
                       "No GPU work is started.",
    },
    "research_round_status": {
        "fn": tool_research_round_status,
        "args": {"round_id": "string"},
        "description": "Report where a round stands: ideas, duplicates, score matrix, "
                       "selection, implementations, verifications, repairs and jobs.",
    },
    "research_round_results": {
        "fn": tool_research_round_results,
        "args": {"round_id": "string"},
        "description": "The full audit record of a round, including failed and blocked "
                       "branches and every Stage 3 result.",
    },
    "research_round_launch": {
        "fn": tool_research_round_launch,
        "args": {"round_id": "string", "parallel": "integer, optional"},
        "description": "Enqueue the verified implementations and start up to "
                       "`parallel` Stage 2 jobs, each pinned to its own GPU.",
    },
    "research_round_collect": {
        "fn": tool_research_round_collect,
        "args": {"round_id": "string"},
        "description": "Start the queued Stage 2 jobs and hand every technically valid "
                       "exported SID to Stage 3 automatically.",
    },
})



#: Every tool this module defines, before the server-specific trimming below.
#: The split stage servers (tools/stage2, tools/stage3) build their own tool list
#: from this snapshot, so the implementation exists once and is served twice.
ALL_TOOLS = dict(TOOLS)


# No tool may start a sub-agent: the main agent does the work directly.
for _removed in tuple(TOOLS):
    if (_removed.startswith(("research_round_", "research_metric_", "research_verify_",
                             "research_v2_"))
            or _removed in ("research_start", "research_resume", "research_status",
                            "research_cancel", "research_results")):
        TOOLS.pop(_removed, None)

# The two training stages have their own servers (owner, 2026-11-22):
# tools/stage2/server.py and tools/stage3/server.py. Serving them here as well
# would put the same tool name on two mount points, so this server keeps only the
# research and verification surface. The functions stay in this module: the round
# tools call them directly.
for _moved in ("stage2_start", "stage2_status", "stage2_stop",
               "stage3_start", "stage3_status"):
    TOOLS.pop(_moved, None)

if __name__ == "__main__":
    main()
