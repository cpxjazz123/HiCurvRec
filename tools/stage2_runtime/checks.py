"""The checks every candidate must pass, whatever its mechanism is.

A candidate may fail the experiment. It must not fail because its entry point
cannot run, because the reconstruction gradient never reaches the encoder,
because the four ranks deadlock, or because the SID it exports is not a valid
identifier. Those four things are the same question for every mechanism, so they
are asked by the framework and not by the candidate's own smoke test.

Each check returns a dict with a ``status`` of ``PASS``, ``FAIL`` or
``NOT_RUN`` and a ``detail`` that a reviewer can read. ``NOT_RUN`` is not a
pass: the admission treats it as missing evidence.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import contract

def _scratch_dir(tree: Path) -> Path:
    """Where a conformance run writes: inside results, never inside the tree.

    A check that writes into the candidate tree pollutes the very snapshot the
    review hashes, and a directory inside a tree can break the marker that
    resolves the repository root.
    """
    root = contract.resolve_root()
    # The tree is judged where it stands (owner, 2026-11-22: no `_admission_` copy),
    # so its own name is the whole key and both checks agree on the directory.
    name = Path(tree).name
    scratch = root.joinpath("results", "stage2_RQ-VAE", "_conformance", name)
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch


def _python_for() -> str:
    """The Stage 2 interpreter, as the frozen contract sets it."""
    from . import contract
    return contract.STAGE2_PYTHON


def _constants_from_config(loader_file: Path, config_file: Path) -> dict:
    """The frozen constants of a tree that reads them from its own config loader.

    The loader is the tree's own module, so a candidate cannot pass the check with
    one set of values and train with another: this is the code the trainer imports.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("_candidate_train_config", loader_file)
    if spec is None or spec.loader is None:
        raise RuntimeError("the config loader cannot be imported: " + str(loader_file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_train_config(config_file)
    return {name: getattr(config, name) for name in
            ("EPOCHS", "BATCH_SIZE_PER_RANK", "LR", "WEIGHT_DECAY", "CODEBOOK_NUM",
             "CODEBOOK_DIM", "GRADIENT_CLIP_NORM", "SEED")}


RECIPE_FIELDS = (
    "EPOCHS",
    "BATCH_SIZE_PER_RANK",
    "LR",
    "WEIGHT_DECAY",
    "HIDDEN_SIZES",
    "CODEBOOK_NUM",
    "CODEBOOK_SIZE",
    "CODEBOOK_DIM",
    "GRADIENT_CLIP_NORM",
    "SEED",
)
GLOBAL_BATCH_FIELD = "GLOBAL_BATCH_SIZE"


def _normalise_recipe_value(value):
    if isinstance(value, (list, tuple)):
        return tuple(_normalise_recipe_value(item) for item in value)
    return value


def _literal_assignments(entry: Path, names: set[str]) -> dict:
    if not entry.is_file():
        return {}
    try:
        parsed = ast.parse(entry.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}
    found = {}
    for node in parsed.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                try:
                    found[target.id] = _normalise_recipe_value(ast.literal_eval(node.value))
                except (ValueError, SyntaxError):
                    continue
    return found


def effective_recipe(tree: Path | str) -> tuple[dict, dict]:
    """Read the effective frozen training recipe a tree will actually run.

    Config-backed trees are read through their own ``train_config.py`` loader,
    exactly as the trainer reads them; literal-only trainers are parsed from
    top-level assignments.  A malformed config loader fail-closes with ``_error``
    instead of falling back to guessed defaults.
    """
    tree = Path(tree).resolve()
    entry = tree / "train_rqvae.py"
    config_file = tree / "config" / "train_config.json"
    loader_file = tree / "train_config.py"
    extras = _literal_assignments(entry, {GLOBAL_BATCH_FIELD})
    if config_file.is_file() and loader_file.is_file():
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("_candidate_tree_config", loader_file)
            if spec is None or spec.loader is None:
                raise RuntimeError("config loader cannot be imported")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            config = module.load_train_config(config_file)
            recipe = {name: _normalise_recipe_value(getattr(config, name))
                      for name in RECIPE_FIELDS if hasattr(config, name)}
            return recipe, extras
        except Exception as exc:                              # noqa: BLE001
            return {"_error": "config cannot be read: " + str(exc)[:200]}, extras
    if not entry.is_file():
        return {"_error": "train_rqvae.py is missing"}, extras
    return _literal_assignments(entry, set(RECIPE_FIELDS)), extras


def check_launch_recipe(tree: Path | str, *, baseline: Path | str | None = None) -> dict:
    """Refuse a launch whose effective recipe differs from the frozen baseline.

    The canonical baseline is the only reference for framework-owned hyperparameters.
    This is deliberately a launch gate rather than a diagnostic: a candidate copied
    from the baseline must not silently run with a different batch size, epoch count,
    optimizer or quantizer recipe.
    """
    tree = Path(tree).resolve()
    from .baseline import baseline_path

    baseline_tree = Path(baseline) if baseline is not None else baseline_path()
    baseline_tree = baseline_tree.resolve()
    base_recipe, base_extras = effective_recipe(baseline_tree)
    if "_error" in base_recipe:
        return {"status": "FAIL", "name": "launch_recipe", "tree": str(tree),
                "baseline_tree": str(baseline_tree),
                "detail": "canonical baseline recipe cannot be read: " + str(base_recipe["_error"])}
    candidate_recipe, candidate_extras = effective_recipe(tree)
    if "_error" in candidate_recipe:
        return {"status": "FAIL", "name": "launch_recipe", "tree": str(tree),
                "baseline_tree": str(baseline_tree),
                "detail": "candidate recipe cannot be read: " + str(candidate_recipe["_error"])}
    mismatched = {}
    for name in RECIPE_FIELDS:
        if name not in base_recipe:
            continue
        expected = base_recipe[name]
        if name not in candidate_recipe:
            mismatched[name] = {"expected": expected, "found": "<missing>"}
        elif candidate_recipe[name] != expected:
            mismatched[name] = {"expected": expected, "found": candidate_recipe[name]}
    if isinstance(base_recipe.get("BATCH_SIZE_PER_RANK"), int):
        expected_global = base_extras.get(
            GLOBAL_BATCH_FIELD, base_recipe["BATCH_SIZE_PER_RANK"] * contract.WORLD_SIZE
        )
        if GLOBAL_BATCH_FIELD in candidate_extras:
            found_global = candidate_extras[GLOBAL_BATCH_FIELD]
            if found_global != expected_global:
                mismatched[GLOBAL_BATCH_FIELD] = {
                    "expected": expected_global, "found": found_global
                }
    if mismatched:
        detail = "; ".join(
            f"{name}: candidate={entry['found']!r}, baseline={entry['expected']!r}"
            for name, entry in sorted(mismatched.items())
        )
        return {"status": "FAIL", "name": "launch_recipe", "tree": str(tree),
                "baseline_tree": str(baseline_tree),
                "detail": detail,
                "candidate_recipe": candidate_recipe,
                "baseline_recipe": base_recipe,
                "mismatched": mismatched}
    return {"status": "PASS", "name": "launch_recipe", "tree": str(tree),
            "baseline_tree": str(baseline_tree),
            "detail": "effective training recipe matches the canonical baseline",
            "candidate_recipe": candidate_recipe,
            "baseline_recipe": base_recipe,
            "mismatched": {}}


def check_constants(tree: Path | str) -> dict:
    """The candidate's frozen constants match the table, and its launcher is ours.

    A candidate that changes the epochs, the batch, the learning rate or the seed
    is not the same experiment as the published arms, and a candidate that forks
    its own four-rank job reintroduces the failures the launcher exists to
    prevent.
    """
    tree = Path(tree).resolve()
    entry = tree / "train_rqvae.py"
    if not entry.is_file():
        return {"status": "FAIL", "detail": "the entry point is missing", "name": "constants"}
    text = entry.read_text(encoding="utf-8")
    problems: list = []
    # A trainer may take its constants from `config/train_config.json` through its
    # own `train_config.py` (the frozen baseline does). Then the literal parse below
    # finds `EPOCHS = CONFIG.EPOCHS`, which is not a literal, and the check would
    # reject a faithful tree. The effective values are read the way the trainer
    # reads them, and the literal path stays for trees that declare them directly.
    from_config: dict = {}
    config_file = tree / "config" / "train_config.json"
    loader_file = tree / "train_config.py"
    if config_file.is_file() and loader_file.is_file():
        try:
            from_config = _constants_from_config(loader_file, config_file)
        except Exception as exc:                              # noqa: BLE001
            problems.append("the config cannot be read: " + str(exc)[:200])
    for name, value in (("EPOCHS", contract.FROZEN["epochs"]),
                        ("BATCH_SIZE_PER_RANK", contract.FROZEN["batch_size_per_rank"]),
                        ("LR", contract.FROZEN["learning_rate"]),
                        ("WEIGHT_DECAY", contract.FROZEN["weight_decay"]),
                        ("CODEBOOK_NUM", contract.FROZEN["codebook_num"]),
                        ("CODEBOOK_DIM", contract.FROZEN["codebook_dim"]),
                        ("GRADIENT_CLIP_NORM", contract.FROZEN["gradient_clip_norm"]),
                        ("SEED", contract.FROZEN["seed"])):
        if name in from_config:
            found = from_config[name]
            if found != value:
                problems.append(name + " is " + repr(found) + ", the frozen value is "
                                + repr(value))
            continue
        marker = name + " "
        line = next((row for row in text.splitlines()
                     if row.startswith(marker) and "=" in row), "")
        if not line:
            problems.append("the frozen constant " + name + " is not declared at the top level")
            continue
        _, _, raw = line.partition("=")
        try:
            found = eval(raw.split("#")[0].strip())  # noqa: S307 - a declared constant, not user input
        except Exception:                                     # noqa: BLE001
            problems.append("the constant " + name + " is not a literal")
            continue
        if found != value:
            problems.append(name + " is " + repr(found) + ", the frozen value is " + repr(value))
    # The candidate may name the interpreter, but it may not build the argv of a
    # four-rank job: those two flags are the launcher's.
    if "--nproc_per_node=" in text or "--master_port=" in text:
        problems.append("the candidate builds its own four-rank argv instead of "
                        "calling the framework launcher")
    if problems:
        return {"status": "FAIL", "name": "constants", "detail": "; ".join(problems)}
    return {"status": "PASS", "name": "constants",
            "detail": "the frozen constants match and the launcher is the framework's"}


#: Off by default: the collision gate belongs to `stage3_start` (CLAUDE.md 89).
CHECK_ENTRY_ENFORCE_COLLISION = False


def check_entry(tree: Path | str) -> dict:
    """The real entry point runs one epoch in this process and exports a SID."""
    tree = Path(tree).resolve()
    entry = tree / "train_rqvae.py"
    if not entry.is_file():
        return {"status": "FAIL", "name": "entry", "detail": "the entry point is missing"}
    from tools.stage2_runtime.training_admission import check_receipt, required
    if required(tree):
        # This candidate's real Trainer already completed an actual four-rank
        # epoch and exact checkpoint export through launcher.launch. Revalidate
        # that explicit source-bound run instead of starting the legacy direct
        # single-card t.main() subprocess below.
        try:
            credential = check_receipt(contract.resolve_root(), tree)
            evidence = json.loads(Path(credential["path"]).read_text())
            reports = [(Path(row["path"]), json.loads(Path(row["path"]).read_text()))
                       for row in evidence["validation_reports"]]
            report_path, report = next((path, row) for path, row in reports if row["rank"] == 0)
            sid = report_path.parent / "diagnostic_item_sids.json"
            from .anticollapse import audit_sid
            artifact = audit_sid(sid, enforce_gate=CHECK_ENTRY_ENFORCE_COLLISION)
            if artifact["status"] != "PASS":
                raise ValueError(artifact["detail"])
            return {"status": "PASS", "name": "entry",
                    "detail": "source-bound real four-rank Trainer epoch and exact checkpoint SID verified",
                    "training_admission": credential, "run_id": report["run_id"],
                    "entry_report": str(report_path), "sid": str(sid)}
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, SyntaxError) as exc:
            return {"status": "FAIL", "name": "entry",
                    "detail": "four-rank entry evidence refused: " + str(exc)}
    scratch = _scratch_dir(tree)
    command = [_python_for(), "-c",
               "import os, sys;"
               "os.environ['" + contract.SINGLE_GPU_ENV + "'] = '1';"
               "sys.path.insert(0, '" + str(tree) + "');"
               "import train_rqvae as t;"
               "t.EPOCHS = 1;"
               "t.RESULT_DIR = __import__('pathlib').Path('" + str(scratch) + "');"
               "t.OUTPUT_SID = t.RESULT_DIR / 'sids_for_hgrec.npy';"
               "t.OUTPUT_JSON = t.RESULT_DIR / 'item_sids.json';"
               "t.CHECKPOINT = t.RESULT_DIR / 'rqvae_best.pth';"
               "t.LOG_DIR = t.RESULT_DIR / 'logs';"
               # A trainer computes METRICS_PATH from LOG_DIR when the module
               # is imported, so patching LOG_DIR afterwards does not redirect
               # the metrics stream. Without this line a conformance run
               # TRUNCATES the training metrics of a published run: the check
               # ran one epoch into a tree whose 3000-epoch stream was the
               # evidence for its report, and the stream became one row.
               "setattr(t, 'METRICS_PATH', t.LOG_DIR / 'training_metrics.jsonl')"
               " if hasattr(t, 'METRICS_PATH') else None;"
               # `EXPORT_MANIFEST` is derived from RESULT_DIR at import time, so the same
               # trap as METRICS_PATH: patching RESULT_DIR afterwards left the one-epoch
               # check writing a conformance manifest over a published arm's manifest.
               "setattr(t, 'EXPORT_MANIFEST', t.RESULT_DIR / 'export_manifest.json')"
               " if hasattr(t, 'EXPORT_MANIFEST') else None;"
               "t.main()"]
    # The smoke re-runs the full entry; a cold process pays the torch/sklearn import and
    # the whole init before the one epoch. Route it through the resident warm daemon when
    # the tree is single-card (the daemon forks the child with imports already warm); the
    # plain subprocess below remains the fallback (multi-card trees, no daemon).
    warm_rc = None
    warm_log = scratch / "smoke_run.log"
    smoke_script = scratch / "smoke_entry.py"
    smoke_script.write_text(
        "import os, sys, pathlib\n"
        "os.environ['" + contract.SINGLE_GPU_ENV + "'] = '1'\n"
        "sys.path.insert(0, " + repr(str(tree)) + ")\n"
        "import train_rqvae as t\n"
        "t.EPOCHS = 1\n"
        "t.RESULT_DIR = pathlib.Path(" + repr(str(scratch)) + ")\n"
        "t.OUTPUT_SID = t.RESULT_DIR / 'sids_for_hgrec.npy'\n"
        "t.OUTPUT_JSON = t.RESULT_DIR / 'item_sids.json'\n"
        "t.CHECKPOINT = t.RESULT_DIR / 'rqvae_best.pth'\n"
        "t.LOG_DIR = t.RESULT_DIR / 'logs'\n"
        "if hasattr(t, 'METRICS_PATH'):\n"
        "    t.METRICS_PATH = t.LOG_DIR / 'training_metrics.jsonl'\n"
        "if hasattr(t, 'EXPORT_MANIFEST'):\n"
        "    t.EXPORT_MANIFEST = t.RESULT_DIR / 'export_manifest.json'\n"
        "t.main()\n", encoding="utf-8")
    try:
        from tools.stage2_runtime import launcher as _launcher
        warm_env = {**contract.launch_env(), contract.SINGLE_GPU_ENV: "1"}
        warm_rc = _launcher._stage2_warm_run(smoke_script, warm_env, scratch, warm_log)
    except Exception:  # noqa: BLE001 - the cold subprocess below is the fallback
        warm_rc = None
    if warm_rc is not None:
        if warm_rc != 0:
            tail_text = warm_log.read_text(errors="replace") if warm_log.is_file() else ""
            tail = tail_text.strip().splitlines()[-12:]
            return {"status": "FAIL", "name": "entry",
                    "detail": "the entry point exited " + str(warm_rc) + ": " + " | ".join(tail)}
        sid = scratch / "item_sids.json"
        if not sid.is_file():
            return {"status": "FAIL", "name": "entry", "detail": "one epoch wrote no item_sids.json"}
        from .anticollapse import audit_sid
        artifact = audit_sid(sid, enforce_gate=CHECK_ENTRY_ENFORCE_COLLISION)
        if artifact["status"] != "PASS":
            return {"status": "FAIL", "name": "entry",
                    "detail": "the exported identifier is degenerate: " + artifact["detail"]}
        return {"status": "PASS", "name": "entry",
                "detail": ("one epoch runs and exports the identifier (" + artifact["detail"]
                           + ", collision " + str(artifact["collision"]) + ", "
                           + ("allowed at the stage3 gate)" if artifact["collision"] < 0.4 else "REFUSED at the stage3 gate)"))}
    try:
        done = subprocess.run(command, cwd=str(tree), capture_output=True, text=True,
                              timeout=3600,
                              env={**contract.launch_env(), contract.SINGLE_GPU_ENV: "1"})
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "name": "entry", "detail": "one epoch did not finish in an hour"}
    if done.returncode != 0:
        tail = (done.stdout + done.stderr).strip().splitlines()[-12:]
        return {"status": "FAIL", "name": "entry",
                "detail": "the entry point exited " + str(done.returncode) + ": " + " | ".join(tail)}
    sid = scratch / "item_sids.json"
    if not sid.is_file():
        return {"status": "FAIL", "name": "entry", "detail": "one epoch wrote no item_sids.json"}
    from .anticollapse import audit_sid

    # Both switches exist and are OFF, because moving a judgement location is the owner's
    # call (CLAUDE.md 19/89). Flip the constant to gate a one-epoch artifact on the same
    # collision threshold the Stage3 admission uses.
    artifact = audit_sid(sid, enforce_gate=CHECK_ENTRY_ENFORCE_COLLISION)
    if artifact["status"] != "PASS":
        return {"status": "FAIL", "name": "entry",
                "detail": "the exported identifier is degenerate: " + artifact["detail"]}
    return {"status": "PASS", "name": "entry",
            "detail": ("one epoch runs and exports the identifier (" + artifact["detail"]
                       + ", collision " + str(artifact["collision"]) + ", "
                       + artifact["collision_gate"] + " at the stage3 gate)")}


def check_identifier(tree: Path | str) -> dict:
    """The exported identifier is technically valid: unique, in range, four tokens."""
    tree = Path(tree).resolve()
    scratch = _scratch_dir(tree)
    sid = scratch / "item_sids.json"
    if not sid.is_file():
        return {"status": "NOT_RUN", "name": "identifier",
                "detail": "the entry check did not produce an identifier"}
    try:
        rows = json.loads(sid.read_text())
    except (OSError, ValueError) as exc:
        return {"status": "FAIL", "name": "identifier", "detail": "unreadable: " + str(exc)}
    values = list(rows.values()) if isinstance(rows, dict) else list(rows)
    if not values:
        return {"status": "FAIL", "name": "identifier", "detail": "the identifier is empty"}
    length = len(values[0])
    if any(len(row) != length for row in values):
        return {"status": "FAIL", "name": "identifier", "detail": "the tokens are ragged"}
    unique = len({tuple(row) for row in values})
    if unique != len(values):
        return {"status": "FAIL", "name": "identifier",
                "detail": str(len(values) - unique) + " identifiers repeat"}
    return {"status": "PASS", "name": "identifier",
            "detail": str(unique) + " unique identifiers of " + str(length) + " tokens"}


def _visible_device_list() -> str:
    """The cards this host actually exposes, as CUDA_VISIBLE_DEVICES wants them.

    A hard-coded "0,1,2,3" is wrong on any host with fewer than four cards: the
    probe would fail on ranks 1..3 with an invalid device ordinal and the
    admission would refuse a healthy tree. The ranks share whatever is visible,
    which is exactly what the single-card layout does at run time.
    """
    import subprocess
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30)
        indices = [line.strip() for line in done.stdout.splitlines() if line.strip()]
        if done.returncode == 0 and indices:
            return ",".join(indices)
    except (OSError, subprocess.SubprocessError):
        pass
    return "0"


def check_four_rank(tree: Path | str) -> dict:
    """The four-rank step finishes and a rank-0 evaluation does not wait."""
    tree = Path(tree).resolve()
    # The four-rank property is a framework invariant, not the mechanism's own
    # artifact: the probe lives in the framework and runs with the candidate tree
    # as its working directory, so a candidate that ships no script of its own is
    # still probed. A tree that does ship one keeps using it.
    own = tree / "ddp_check.py"
    script = own if own.is_file() else Path(__file__).resolve().parent / "ddp_probe.py"
    if not script.is_file():
        return {"status": "NOT_RUN", "name": "four_rank",
                "detail": "the framework's four-rank probe is missing"}
    torchrun = Path(_python_for()).with_name("torchrun")
    # A host with fewer than four cards runs as many ranks as it has: the
    # invariant this check defends is "the ranks this host can start finish and a
    # rank-0 evaluation does not wait", and a single-card host proves it with one
    # rank. The mode is recorded, never silently reported as the four-card run.
    devices = _visible_device_list().split(",")
    nproc = max(1, min(int(contract.WORLD_SIZE), len(devices)))
    attempts = []
    for attempt in range(2):
        try:
            done = subprocess.run(
                [str(torchrun), "--standalone", "--nproc_per_node=" + str(nproc),
                 "--master_port=" + str(contract.STAGE2_PORT + 10 + attempt), str(script)],
                cwd=str(tree), capture_output=True, text=True, timeout=1200,
                env={**contract.launch_env(),
                     "CUDA_VISIBLE_DEVICES": _visible_device_list()})
        except subprocess.TimeoutExpired:
            return {"status": "FAIL", "name": "four_rank",
                    "detail": "the four-rank step did not finish: a collective mismatch"}
        if done.returncode == 0 and "DDP_PASS" in done.stdout:
            detail = ("the four ranks finish and the rank-0 evaluation does not wait"
                      if nproc >= int(contract.WORLD_SIZE) else
                      "single-card host: %d rank(s) on %d visible card(s) finish and the "
                      "rank-0 evaluation does not wait" % (nproc, len(devices)))
            if attempts:
                detail += " (a first attempt failed transiently: " + attempts[0][:200] + ")"
            return {"status": "PASS", "name": "four_rank", "detail": detail}
        tail = (done.stdout + done.stderr).strip().splitlines()[-40:]
        attempts.append("exit " + str(done.returncode) + ": " + " | ".join(tail))
        # A deadlock does not fix itself, and a second attempt would hang the
        # admission for another twenty minutes: only a crash is retried.
        if "Traceback" in " ".join(tail) and "NCCL" not in " ".join(tail):
            break
    return {"status": "FAIL", "name": "four_rank", "detail": " | ".join(attempts[-1:])}


#: The operators a candidate may not define: the geometry belongs to the
#: framework's contract module.
_FORBIDDEN_OPERATORS = ("expmap0", "logmap0", "expmap", "logmap", "mobius_add",
                        "poincare_distance", "clamp_ball", "exp0_c", "log0_c",
                        "squared_distance_c", "distance_c",
                        # the Lorentz model of the same curvature: the framework
                        # owns it for the same reason it owns the ball
                        "minkowski_dot", "lorentz_exp", "lorentz_log",
                        "lorentz_exp_origin", "lorentz_log_origin",
                        "lorentz_parallel_transport", "lorentz_lift")


def _baseline_tree() -> Path | None:
    """The baseline the candidates are derived from, when it can be located."""
    try:
        from tools.stage2_runtime.baseline import baseline_path
        path = Path(baseline_path()).resolve()
        return path if path.is_dir() else None
    except Exception:                                      # noqa: BLE001
        return None


def check_names(tree: Path | str) -> dict:
    """The trainer must bind every module-level name it reads.

    The fault this refuses: the accepted-state restore record named
    ``NUM_EPOCHS``, the trainer defines ``EPOCHS``, and a complete 3000-epoch run
    died in the export with ``NameError`` -- no SID, reported as incomplete.
    """
    tree = Path(tree).resolve()
    entry = tree / "train_rqvae.py"
    if not entry.is_file():
        return {"status": "FAIL", "name": "names", "detail": "the entry point is missing"}
    from tools.stage2_runtime.tests.test_trainer_names import find_undefined_globals
    names = find_undefined_globals(entry.read_text(encoding="utf-8"))
    if names:
        return {"status": "FAIL", "name": "names",
                "detail": "the trainer references unbound module-level names: "
                          + ", ".join(names)}
    return {"status": "PASS", "name": "names",
            "detail": "every module-level name the trainer reads is bound"}


def check_collectives(tree: Path | str) -> dict:
    """Every collective in the trainer must be entered by every rank.

    The fault this refuses: a broadcast inside ``if rank == 0`` left the NCCL
    communicator out of step, and the following gradient all-reduces mixed
    buffers from different steps. The partition was healthy at epoch 50 and
    collapsed to 0.999 within three hundred epochs.
    """
    tree = Path(tree).resolve()
    entry = tree / "train_rqvae.py"
    if not entry.is_file():
        return {"status": "FAIL", "name": "collectives",
                "detail": "the entry point is missing"}
    from tools.stage2_runtime.tests.test_collectives import (
        find_rank_branch_collectives,
    )
    hits = find_rank_branch_collectives(entry.read_text(encoding="utf-8"))
    if hits:
        return {"status": "FAIL", "name": "collectives",
                "detail": "a collective is entered by one rank only: " + "; ".join(
                    f"line {line} dist.{name} under {condition!r}"
                    for line, name, condition in hits)}
    return {"status": "PASS", "name": "collectives",
            "detail": "every collective call is reached by every rank"}


def check_geometry_contract(tree: Path | str) -> dict:
    """The candidate uses the canonical geometry module and defines no other.

    A candidate that writes its own exponential or distance re-opens exactly the
    class of defect the contract exists to stop: two files that disagree about
    what curvature means.
    """
    import hashlib
    import re

    tree = Path(tree).resolve()
    canonical = Path(__file__).resolve().parents[1] / "geometry" / "poincare_contract.py"
    copy = tree / "model" / "poincare_contract.py"
    # The baseline is the tree the candidate was derived from. A definition or a
    # missing module that the baseline ALREADY had is inherited, not introduced
    # by this candidate: the contract forbids NEW geometry, and rejecting an
    # inherited file would reject every candidate derived from that baseline.
    baseline = _baseline_tree()
    if baseline is not None and tree == baseline:
        # The baseline is the reference: it defines the geometry every candidate
        # inherits, so it is conformant to itself by construction.
        return {"status": "PASS", "name": "geometry_contract",
                "detail": "the frozen baseline is the reference tree"}
    # A missing module is not a defect by itself: a tree that derives from a
    # baseline without the module (the frozen TIGER_RQ-VAE is one) cannot drop
    # what it never had. The scan below is the real rule: no NEW definition and
    # no foreign import of a geometry operator.
    if copy.is_file() and canonical.is_file():
        if hashlib.sha256(copy.read_bytes()).hexdigest() != \
                hashlib.sha256(canonical.read_bytes()).hexdigest():
            return {"status": "FAIL", "name": "geometry_contract",
                    "detail": "the candidate's copy of the geometry module was modified"}
    # The whole tree is scanned, not only model/: a candidate can define the
    # operator in its trainer or in a sub-package, and a call to a foreign
    # implementation is the same defect in another shape.
    for path in sorted(tree.rglob("*.py")):
        relative = path.relative_to(tree)
        if any(part in ("logs", "results", "dataset", "__pycache__", "ckpt")
               for part in relative.parts):
            continue
        if str(relative).replace("\\", "/") == "model/poincare_contract.py":
            continue
        if baseline is not None:
            original = baseline / relative
            if original.is_file() and original.read_bytes() == path.read_bytes():
                continue  # inherited from the baseline, not introduced here
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in _FORBIDDEN_OPERATORS:
            if re.search(r"^\s*def\s+" + re.escape(name) + r"\s*\(", text, re.M):
                return {"status": "FAIL", "name": "geometry_contract",
                        "detail": "the candidate defines its own " + name +
                                  " in " + str(relative) + "; the geometry is the framework's"}
            if re.search(r"^\s*(from|import)\s+.*\b" + re.escape(name) + r"\b",
                         text, re.M) and "poincare_contract" not in text:
                return {"status": "FAIL", "name": "geometry_contract",
                        "detail": "the candidate imports a foreign " + name +
                                  " in " + str(relative) +
                                  "; the geometry is the framework's"}
    return {"status": "PASS", "name": "geometry_contract",
            "detail": "the candidate uses the canonical geometry module and defines no other"}


def check_assignment_rule(tree: Path | str) -> dict:
    """The baseline's Sinkhorn-balanced assignment stays; the mechanism's score
    is its cost matrix.

    The baseline's level assignment is Sinkhorn-balanced, and the balancing is
    what keeps the quantiser's codebook usage even. A mechanism that takes the
    level index by a plain argmin over its own score replaces that rule, and
    the codebook collapses: the arm of round_20261105_144909_130 used 42 of 256
    level-1 codes against the reference arm's 241, the largest code took 31% of
    the items, and the three-level collision reached 0.703 against the
    reference's 0.065. The mechanism's score belongs INSIDE the balanced
    assignment.
    """
    tree = Path(tree).resolve()
    sources = {}
    for path in sorted(tree.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        sources[str(path.relative_to(tree))] = path.read_text(encoding="utf-8",
                                                              errors="replace")
    if not sources:
        return {"status": "FAIL", "name": "assignment_rule",
                "detail": "the tree carries no source to inspect"}
    text = "\n".join(sources.values())
    balanced = "sinkhorn" in text.lower()
    if not balanced:
        return {"status": "FAIL", "name": "assignment_rule",
                "detail": "the tree no longer contains the baseline's Sinkhorn "
                          "balanced assignment: the mechanism may change the "
                          "assignment's COST, never the assignment rule"}
    offenders = []
    for name, source in sources.items():
        for number, line in enumerate(source.splitlines(), start=1):
            stripped = line.strip()
            if "argmin" not in stripped:
                continue
            if not any(token in stripped for token in
                       ("score", "off", "mechanism", "D_k", "distance -", "distances -")):
                continue
            offenders.append("%s:%d: %s" % (name, number, stripped[:120]))
    if offenders:
        return {"status": "FAIL", "name": "assignment_rule",
                "detail": "the level index is taken by a plain argmin over the "
                          "mechanism's score, which replaces the balanced "
                          "assignment: " + "; ".join(offenders[:3])[:300]}
    return {"status": "PASS", "name": "assignment_rule",
            "detail": "the balanced assignment is the rule and the mechanism's "
                      "score enters it as the cost"}


def check_reference_agreement(tree: Path | str) -> dict:
    """The declared equations, rebuilt from their SymPy statements and compared.

    A mechanism declares its continuous surface in reference_contract.json; the
    check rebuilds that surface independently (sympytorch) and compares values,
    gradients and torch.autograd.gradcheck on both sides, in double precision.
    The agent that wrote the mechanism does not also write the only statement
    of what it computes. A tree without a contract is recorded as NOT_APPLICABLE
    with its reason, never as a pass.
    """
    tree = Path(tree).resolve()
    contract_file = tree / "reference_contract.json"
    if not contract_file.is_file():
        return {"status": "NOT_APPLICABLE", "name": "reference_agreement",
                "detail": "the tree declares no reference_contract.json"}
    command = [_python_for(), "-m", "tools.stage2_runtime.reference",
               "--tree", str(tree)]
    # The comparison imports the candidate's own module, so the tree is the
    # working directory and the first entry of the import path.
    import os
    environment = dict(os.environ)
    root = str(contract.resolve_root())
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(tree), root] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []))
    try:
        done = subprocess.run(command, cwd=str(tree), env=environment,
                              capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "name": "reference_agreement",
                "detail": "the reference comparison did not finish in fifteen minutes"}
    lines = [line for line in done.stdout.strip().splitlines() if line.startswith("{")]
    if not lines:
        return {"status": "FAIL", "name": "reference_agreement",
                "detail": "the comparison produced no report: " +
                          (done.stdout + done.stderr).strip()[-300:]}
    report = json.loads(lines[-1])
    status = report.get("status")
    coupling = report.get("coupling") or {}
    if status == "OK":
        detail = "; ".join(
            f"{call['name']}: values {call.get('value_max_abs_diff', 0):.1e}, "
            f"gradients {call.get('gradient_max_abs_diff', 0):.1e}, gradcheck "
            f"{call.get('gradcheck_candidate')}/{call.get('gradcheck_reference')}"
            for call in report.get("calls") or [])
        if coupling.get("status") == "PASS":
            detail += ("; the behaviour moves the computation ("
                       + str(coupling.get("max_abs_difference")) + ")")
        else:
            # The behaviour term cannot move the computation: the mechanism
            # cannot change the assignment through it, and the candidate is
            # refused here rather than after a training run.
            return {"status": "FAIL", "name": "reference_agreement",
                    "detail": "the coupling surface: " + str(coupling.get("reason"))[:300]}
        return {"status": "PASS", "name": "reference_agreement", "detail": detail,
                "coupling": coupling}
    return {"status": status or "FAIL", "name": "reference_agreement",
            "detail": str(report.get("reason"))[:400]}


def check_encoder_gradient(tree: Path | str) -> dict:
    """The reconstruction reaches the ENCODER of the candidate's own model.

    The three implementations of the frozen specification can agree perfectly
    and the real encoder can still receive nothing - an accidental ``detach`` in
    the wiring, a quantization path without the straight-through estimator.
    The probe loads the candidate's model, runs one forward and one backward
    with the RECONSTRUCTION loss alone (the quantisation loss would reach the
    encoder through the commitment term even when the straight-through is
    missing) and reports whether the encoder's parameters received a gradient.
    """
    tree = Path(tree).resolve()
    command = [_python_for(), "-m", "tools.stage2_runtime.gradient_probe",
               "--tree", str(tree)]
    import os
    environment = dict(os.environ)
    root = str(contract.resolve_root())
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(tree), root] + ([environment["PYTHONPATH"]]
                             if environment.get("PYTHONPATH") else []))
    try:
        done = subprocess.run(command, cwd=str(tree), env=environment,
                              capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "name": "encoder_gradient",
                "detail": "the probe did not finish in twenty minutes"}
    lines = [line for line in done.stdout.strip().splitlines() if line.startswith("{")]
    if not lines:
        return {"status": "FAIL", "name": "encoder_gradient",
                "detail": "the probe produced no report: " +
                          (done.stdout + done.stderr).strip()[-300:]}
    report = json.loads(lines[-1])
    status = str(report.get("status") or "FAIL")
    if status == "PASS":
        return {"status": "PASS", "name": "encoder_gradient",
                "detail": str(report.get("detail"))}
    return {"status": "FAIL", "name": "encoder_gradient",
            "detail": str(report.get("reason") or report.get("detail"))[:300]}


def check_assignment_floor(tree: Path | str) -> dict:
    """The candidate must carry the assignment floor (stage2/anticollapse).

    Machine-made: the tree's own quantiser is imported in a fresh interpreter and given a
    cost matrix where only a few codewords are reachable. A tree without the floor -- or
    with a quantiser the patcher does not recognise -- FAILs, because nothing then prevents
    the absorbing state that killed 193 of 256 codewords in round 1.
    """
    from .anticollapse import ReadOnlyBaseline, UnknownTree, verify_tree
    tree = Path(tree).resolve()
    python = getattr(contract, "STAGE2_PYTHON", None)
    try:
        verdict = verify_tree(tree, python=python)
    except (UnknownTree, ReadOnlyBaseline) as error:
        return {"status": "FAIL", "name": "assignment_floor", "detail": str(error)[:400]}
    if not verdict.get("ok"):
        detail = verdict.get("reason") or ("%s/%s codewords survived a collapsed cost"
                                           % (verdict.get("used"), verdict.get("codewords")))
        return {"status": "FAIL", "name": "assignment_floor", "detail": detail[:400]}
    return {"status": "PASS", "name": "assignment_floor",
            "detail": "%s: %s/%s codewords" % (verdict["family"], verdict["used"],
                                               verdict["codewords"])}


def check_behavior_graph(tree: Path | str) -> dict:
    """Verify the canonical graph or the source-bound named visible contract.

    Issue252 authorizes an audited visible-user graph when the canonical graph
    contains structural held-out behavior. Graph-free trees remain NOT_APPLICABLE.
    """
    from . import graph_contract
    verdict = graph_contract.inspect_tree(tree)
    result = {"status": verdict["status"], "name": "behavior_graph",
              "detail": verdict["detail"]}
    if "identity" in verdict:
        result["identity"] = verdict["identity"]
    return result


def run_all(tree: Path | str) -> dict:
    """The conformance report of one candidate tree."""
    tree = Path(tree).resolve()
    # Entry and graph integrity are the two machine gates (§88/§89b, Issue252).
    # The other diagnostics remain standalone checks.
    checks = [check_entry(tree), check_behavior_graph(tree)]
    passed = all(check["status"] in ("PASS", "NOT_APPLICABLE") for check in checks)
    admissible = passed
    return {"tree": str(tree), "passed": passed, "admissible": admissible,
            "checks": checks}
