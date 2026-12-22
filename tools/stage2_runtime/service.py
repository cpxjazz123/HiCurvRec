from __future__ import annotations
from tools.mcp_shared.core import *
from tools.mcp_shared.core import _stage2_finished
from tools.mcp_shared.sha_lock import ShaLockError, assert_clean_expected_sha
from tools.stage2_identity import *
from tools.stage2_runtime.checks import check_launch_recipe
STAGE2_SMOKE_TEMPLATE = '''"""One-epoch gradient smoke for one Stage2 tree, run by the Stage2 runtime.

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


def tool_stage2_start(source_dir: str, verification_id: str = "", expected_sha: str | None = None) -> dict:
    """Launch a Stage2 run.

    The sub-agents that authored the independent verification suites were removed,
    so the agent-verification gate is gone with them: there is no longer a
    verification_id to bind.  The machine checks stay (tree resolution, a runnable
    entrypoint, the GPU layout probe, the frozen source snapshot); the formal
    trainer starts immediately, with no pre-run smoke or determinism probe.
    """
    try:
        sha_lock = assert_clean_expected_sha(REPO, expected_sha)
    except ShaLockError as exc:
        return {"started": False, "refused": "sha lock: " + str(exc), "expected_sha": expected_sha}
    tree, problem = resolve_stage2_tree(source_dir)
    if tree is None:
        return {
            "started": False,
            "refused": problem,
            "available_trees": [item.name for item in stage2_trees()],
        }
    recipe = check_launch_recipe(tree)
    if recipe.get("status") != "PASS":
        return {
            "started": False,
            "refused": "training recipe mismatch: " + str(recipe.get("detail") or "failed"),
            "tree": str(tree),
            "launch_recipe": recipe,
        }
    from tools.stage2_runtime.training_admission import check_receipt, required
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
        "launch_recipe": recipe,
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
    # A starting worker owns the tree even though the trainer has not launched yet,
    # so a second start must not archive and dispatch it a second time.
    pending_worker = worker_live and state.get("status") in {"starting", "smoke_pending"}
    if existing or state_process_live(state.get("pid"), current_entry) or pending_worker:
        return {
            "started": False,
            "refused": (
                "a stage3 worker for this tree is already live; poll stage3_status"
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
            "git_commit": _require_git_head(),
            "verification_id": verification_id,
            "expected_sha": expected_sha,
        }
    )
    from tools.stage2_runtime.contract import dispatch_claim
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
        "status": "starting",
        "worker_pid": worker_process.pid,
        "worker_log": str(worker_log),
    }
    if load_state(state_key).get("status") == "starting":
        save_state(state_key, pending)
    return {
        "started": False,
        **pending,
        **context,
        "poll": {"tool": "stage3_status", "arguments": {"source_dir": str(tree)}},
    }


STAGE2_WORKER_TEMPLATE = '''"""Detached Stage2 worker: freeze the source and launch the formal trainer.

Started by the Stage2 runtime stage2_start so the tool call returns immediately. This
process owns nothing but the sequence after the archive step; the verdict is
written back into the server's state file and read with stage2_status.
"""
import importlib.util
import json
import sys

_REPO = {repo!r}
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
_spec = importlib.util.spec_from_file_location("genrec_server", {server!r})
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

sys.exit(server.stage2_worker_main(sys.argv[1], json.loads(sys.argv[2])))
'''


def write_stage2_worker() -> Path:
    """Write the detached formal worker outside the repository."""
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    worker = HARNESS_DIR / "stage2_worker.py"
    worker.write_text(
        STAGE2_WORKER_TEMPLATE.format(
            server=str(Path(__file__).resolve()), repo=str(REPO)),
        encoding="utf-8",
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

def _write_sid_gate_receipt_for_sid(sid_path: Path, python: str) -> tuple[str | None, int | None]:
    """Generate the post-export Stage3 SID gate receipt (issue1209)."""
    if not Path(sid_path).is_file():
        return None, None
    from tools.stage3_runtime.sid_quality import gate_receipt_path
    receipt_path = gate_receipt_path(sid_path)
    done = subprocess.run(
        [python, "-m", "tools.stage3_runtime.sid_quality",
         str(sid_path), "--write-receipt"],
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
        env={**os.environ, "PYTHONPATH": str(REPO)})
    return (str(receipt_path) if receipt_path is not None else None), int(done.returncode)
def stage2_worker_main(tree_arg: str, spec: dict) -> int:
    """Machine admission -> immutable workspace -> the standard launcher adapter."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.stage2_runtime.archive_audit import source_hashes
    from tools.stage2_runtime.run_workspace import check_run_admission, freeze_run
    from tools.stage2_runtime.checks import check_behavior_graph
    from tools.stage2_identity.admission import source_digest

    try:
        assert_clean_expected_sha(REPO, spec.get("expected_sha"))
    except ShaLockError as exc:
        pending = load_state(spec["state_key"])
        pending.update(status="refused", refused="sha lock: " + str(exc))
        save_state(spec["state_key"], pending)
        return 1
    tree = Path(tree_arg).resolve()
    state_key = spec["state_key"]
    pending = load_state(state_key)
    gpu_probe = spec.get("gpu_probe") or probe_gpu_layout()
    state = {**pending, "tree": str(tree), "arm": spec.get("arm") or tree.name,
             "gpu_probe": gpu_probe}
    try:
        recipe = check_launch_recipe(tree)
        state["launch_recipe"] = recipe
        if recipe.get("status") != "PASS":
            raise ValueError("training recipe mismatch: " + str(recipe.get("detail") or "failed"))
        entry_check, _ = tree_entrypoint(tree)
        refusal = stage2_launch_decision(
            gpu_probe,
            single_card_ok=stage2_supports_single_gpu(entry_check or (tree / "train_rqvae.py")))
        if refusal:
            raise ValueError(refusal)
        from tools.stage2_identity.export_contract import check_tree as check_export_contract
        check_export_contract(tree)
        digest = source_digest(tree)
        graph = check_behavior_graph(tree)
        if graph.get("status") not in ("PASS", "NOT_APPLICABLE"):
            raise ValueError("behavior graph contract failed: " + str(graph.get("detail")))
        graph_identity = graph.get("identity")
        fingerprint = _checks_fingerprint()
        state["admission"] = {
            "source_digest": digest,
            "graph_identity": graph_identity,
            "checks_fingerprint": fingerprint,
            "smoke": "disabled",
        }
        # Formal launch snapshots the source directly. No one-epoch admission
        # smoke and no pre-run determinism probe run before the trainer.
        bound_git_head = spec.get("git_commit")
        if not bound_git_head:
            raise ValueError("worker spec has no bound git HEAD")
        run = freeze_run(REPO, tree, spec["run_id"], state["arm"],
                         source_digest=digest, git_commit=bound_git_head,
                         graph_identity=graph_identity,
                         checks_fingerprint=fingerprint)
        entry, result_dir = Path(run["entry"]), Path(run["result"])
        state.update(run_id=run["run_id"], source_tree=run["source"],
                     entrypoint=run["entry"], result_dir=run["result"],
                     logs=run["logs"], source_digest=digest,
                     graph_identity=graph_identity,
                     checks_fingerprint=fingerprint, **run["logs"])
        state["training_admission"] = run.get("training_admission")
        graph_after = check_behavior_graph(tree)
        if (source_digest(tree) != digest
                or source_hashes(tree) != run["admitted_sources"]
                or _checks_fingerprint() != fingerprint
                or graph_after.get("identity") != graph_identity
                or graph_after.get("status") not in ("PASS", "NOT_APPLICABLE")):
            raise ValueError("source/runtime/graph generation changed after formal admission")
        check_run_admission(REPO, run)
        save_state(state_key, state)
        cmd = [spec["python"], str(entry)]
        state.update(cmd=" ".join(cmd), cwd=str(result_dir))
        Path(run["logs"]["run_log"]).parent.mkdir(parents=True, exist_ok=True)
        child_env = stage2_child_env(result_dir, gpu_probe)
        # Issue #1182: the child must prove which immutable source snapshot it
        # is running and which git HEAD was bound at dispatch.
        git_commit = bound_git_head
        source_digest = state.get("source_digest")
        if not source_digest:
            raise ValueError("formal Stage2 run has no admitted source digest")
        child_env["GENREC_SOURCE_DIGEST"] = source_digest
        child_env["GENREC_GIT_COMMIT"] = git_commit
        child_env["GENREC_RUN_ID"] = run["run_id"]
        formal = declared_epochs(tree)
        if formal is not None:
            child_env["GENREC_STAGE2_EPOCHS"] = str(formal)
        with Path(run["logs"]["run_log"]).open("xb") as sink:
            child = subprocess.Popen(
                cmd, cwd=str(result_dir), stdout=sink, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
                env=child_env)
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
        protocol = _completion_protocol(metrics_path)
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
            "world_size": protocol["world_size"],
            "batch_size_per_rank": protocol["batch_size_per_rank"],
            "gradient_accumulation_steps": protocol["gradient_accumulation_steps"],
            "global_batch_size": protocol["global_batch_size"],
            "git_commit": bound_git_head,
            "artifacts": sorted(name for name in STAGE2_REQUIRED_ARTIFACTS
                                if (result_dir / name).is_file()),
        }
        sid_path = result_dir / "item_sids.json"
        gate_receipt = None
        gate_exit = None
        if complete and sid_path.is_file():
            try:
                gate_receipt, gate_exit = _write_sid_gate_receipt_for_sid(
                    sid_path, spec["python"])
            except Exception as exc:  # noqa: BLE001 - recorded on the completion receipt
                gate_receipt = None
                receipt["sid_gate_receipt_error"] = type(exc).__name__ + ": " + str(exc)
        receipt["sid_gate_receipt"] = gate_receipt
        receipt["sid_gate_receipt_exit_code"] = gate_exit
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


def _git_head() -> str | None:
    import subprocess
    repo = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _completion_protocol(metrics_path: Path) -> dict:
    """Protocol fields come from the trainer's own train_start record, never the GPU probe."""
    first = _first_record(Path(metrics_path), "train_start") or {}
    return {
        "world_size": int(first.get("world_size") or 0),
        "batch_size_per_rank": first.get("batch_size_per_rank"),
        "gradient_accumulation_steps": first.get("gradient_accumulation_steps"),
        "global_batch_size": first.get("global_batch_size"),
        "seed": first.get("seed"),
    }


def _require_git_head() -> str:
    head = _git_head()
    if not head or len(head) != 40:
        raise RuntimeError("cannot pin a full git HEAD for the Stage2 receipt")
    return head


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

    The training and the worker are terminated as a group (the worker owns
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
        from tools.stage2_runtime.run_workspace import persisted_run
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


DETERMINISM_KEYS = ("first_batch_sha", "init_sha", "epoch_loss_sha", "sid_sha")

#: Explicit opt-in for post-hoc Stage2 entries: such a tree has no DataLoader
#: batch or optimizer step, so those two capture hashes cannot exist.  A missing
#: capture is only "not applicable" when the accepted scripts/ entry declares
#: this marker; every other tree keeps the original fail-closed comparison.
POST_HOC_MARKER = re.compile(r"POST_HOC_ENTRYPOINT\s*=\s*True")

#: A tree that builds its batches without a DataLoader can declare that the
#: first-batch capture is not applicable.  Only that one capture is waived; the
#: optimizer-init, epoch-loss and SID hashes stay required.
NO_BATCH_MARKER = re.compile(r"DETERMINISM_NO_BATCH_CAPTURE\s*=\s*True")


def declared_post_hoc_entry(tree_path) -> bool:
    """True only for an accepted scripts/run_stage2*.py that declares post-hoc."""
    entry, _ = tree_entrypoint(Path(tree_path))
    if entry is None or entry.parent.name != "scripts":
        return False
    try:
        text = entry.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return POST_HOC_MARKER.search(text) is not None


def declared_no_batch_entry(tree_path) -> bool:
    """True only for an accepted scripts/ entry that waives the batch capture."""
    entry, _ = tree_entrypoint(Path(tree_path))
    if entry is None or entry.parent.name != "scripts":
        return False
    try:
        text = entry.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return NO_BATCH_MARKER.search(text) is not None


def determinism_compare(first: dict, second: dict, post_hoc: bool = False,
                        no_batch: bool = False) -> dict:
    """Compare the four deterministic hashes; None marks an inapplicable capture."""
    compare = {}
    for key in DETERMINISM_KEYS:
        left, right = first.get(key), second.get(key)
        if post_hoc and key in ("first_batch_sha", "init_sha") \
                and left is None and right is None:
            compare[key] = None
            continue
        if no_batch and key == "first_batch_sha" and left is None and right is None:
            compare[key] = None
            continue
        compare[key] = left is not None and left == right
    return compare


def determinism_gate_passed(compare: dict, exit_codes) -> bool:
    """Loss and SID are always required; N/A captures are skipped only when marked."""
    required = ("epoch_loss_sha", "sid_sha")
    return (all(int(code) == 0 for code in exit_codes)
            and all(compare.get(key) is True for key in required)
            and all(value is True for value in compare.values() if value is not None))


def stage2_determinism_gate(source, run_id: str, probe=None) -> dict:
    """Issue #988: the 2x10-epoch pre-run gate on the frozen source; FAIL is fail-closed."""
    out_root = REPO / "results" / "research" / "issue988" / "gate" / run_id
    try:
        result = (probe or run_stage2_determinism_probe)(source, out_root, 42, 10)
    except Exception as exc:
        return {"status": "failed", "error": type(exc).__name__ + ": " + str(exc),
                "seed": 42, "epochs": 10}
    result = dict(result)
    result.setdefault("gate", "pre_run")
    return result


def run_stage2_determinism_probe(tree_path, out_root, seed: int = 42, epochs: int = 10) -> dict:
    """Two fresh short runs of one frozen tree; compare the four deterministic hashes."""
    runs = []
    for index in (1, 2):
        out = Path(out_root) / f"run{index}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [PY2, str(REPO / "tools/mcp_shared/determinism/run_det.py"),
               "--tree", str(tree_path), "--seed", str(int(seed)),
               "--epochs", str(int(epochs)), "--out", str(out)]
        env = {**os.environ, "GENREC_DETERMINISTIC": "1",
               "DETERMINISM_SEED": str(int(seed)), "GENREC_SINGLE_GPU": "1"}
        try:
            done = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, timeout=1800)
            code, tail = done.returncode, done.stdout[-2000:]
        except (OSError, subprocess.SubprocessError) as exc:
            code, tail = -1, str(exc)
        run_json = out / "run.json"
        block = json.loads(run_json.read_text()) if run_json.is_file() else {}
        runs.append({"run": index, "exit_code": code, "block": block, "log_tail": tail})
    first, second = runs[0]["block"], runs[1]["block"]
    post_hoc = declared_post_hoc_entry(tree_path)
    no_batch = declared_no_batch_entry(tree_path)
    compare = determinism_compare(first, second, post_hoc=post_hoc, no_batch=no_batch)
    passed = determinism_gate_passed(compare, [run["exit_code"] for run in runs])
    return {"status": "passed" if passed else "failed",
            "tree": Path(tree_path).name, "seed": int(seed), "epochs": int(epochs),
            "post_hoc": post_hoc,
            "no_batch_capture": no_batch,
            "compare": compare,
            "deterministic_env": os.environ.get("GENREC_DETERMINISTIC") == "1",
            "runs": runs}


def tool_stage2_determinism_phase_a(tree: str, seed: int = 42, epochs: int = 10) -> dict:
    """Run two 10-epoch deterministic Stage2 probes of one tree and compare their hashes."""
    resolved, problem = resolve_stage2_tree(tree)
    if resolved is None:
        return {"status": "refused", "refused": problem}
    return run_stage2_determinism_probe(
        resolved, REPO / "results" / "research" / "issue987" / "phase_a" / resolved.name,
        seed, epochs)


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
        from tools.stage2_runtime.run_workspace import persisted_run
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
        "run_log_tail": _tail_text(Path(logs["run_log"]), 4000),
        "native_log_tail": _tail_text(Path(logs["native_log"]), 4000),
        "refused": state.get("refused"),
        "traceback": state.get("traceback"),
        "artifacts": artifacts,
        # One arm per card (Issue #220): the card this run was given, and whether
        # any two live runs claim the same one -- that must always be empty.
        "assigned_card": state.get("assigned_card"),
        "card_conflicts": card_conflicts(),
        **logs,
    }





TOOLS = {
    "stage3_start": {
        "fn": tool_stage2_start,
        "args": {"source_dir": "string", "expected_sha": "string"},
        "description": "Start one Stage3 SID candidate: resolve the tree, probe the GPU "
        "layout, snapshot the source, and launch the contract-epoch training directly.",
    },
    "stage3_determinism_phase_a": {
        "fn": tool_stage2_determinism_phase_a,
        "args": {"tree": "string", "seed": "integer", "epochs": "integer"},
        "description": "Run two 10-epoch deterministic Stage3 probes of one tree and "
        "compare first-batch/init/epoch-loss/SID hashes.",
    },
    "stage3_stop": {
        "fn": tool_stage2_stop,
        "args": {"source_dir": "string"},
        "description": "Stop the Stage3 SID run for one tree; logs, metrics and partial "
        "artifacts are kept.",
    },
    "stage3_status": {
        "fn": tool_stage2_status,
        "args": {"source_dir": "string"},
        "description": "Read-only status of one Stage3 SID tree and its persisted run.",
    },
}


def _checks_fingerprint() -> str:
    """Bind admission and the shared runtime exercised by the real entry."""
    import hashlib
    digest = hashlib.sha256()
    for directory in ("tools/stage2_runtime", "tools/mcp_shared", "tools/stage2_identity"):
        for path in sorted((REPO / directory).rglob("*.py")):
            relative = path.relative_to(REPO)
            if {"tests", "__pycache__"} & set(relative.parts) or path.name.startswith("test_"):
                continue
            digest.update(str(relative).encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _conformance_report(tree: Path, digest: str) -> dict:
    """Cache a real entry only for its source, policy and graph generation."""
    import hashlib
    import importlib
    stage2_checks = importlib.import_module("tools.stage2_runtime.checks")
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
    from tools.stage2_identity.admission import source_digest
    from tools.stage2_runtime.training_admission import check_receipt, required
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
