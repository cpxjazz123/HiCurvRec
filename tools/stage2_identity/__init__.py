from __future__ import annotations
from tools.mcp_shared.core import *
def stage2_trees() -> list[Path]:
    """Every Stage2 source tree: a directory under stage2_RQ-VAE/ holding a trainer.

    The ten-mechanism reproduction candidates (CLAUDE.md §90) live under
    ``stage2_RQ-VAE/reproduce/``, and frozen baselines live under
    ``stage2_RQ-VAE/baseline/``; the top level keeps the other active trees.
    """
    if not STAGE2_ROOT.is_dir():
        return []
    trees = [
        item for item in STAGE2_ROOT.iterdir()
        if item.is_dir() and (item / "train_rqvae.py").is_file()
    ]
    for group in ("reproduce", "baseline"):
        container = STAGE2_ROOT / group
        if container.is_dir():
            trees.extend(
                item
                for item in container.iterdir()
                if item.is_dir() and (item / "train_rqvae.py").is_file()
            )
    return sorted(trees, key=lambda item: item.name)


def resolve_stage2_tree(source_dir: str | None) -> tuple[Path | None, str | None]:
    """Allowlist a Stage2 tree: top level, reproduce/ or baseline/.

    The returned path keeps the logical /home form the repository hardcodes, not
    the /fs04 form that Path.resolve() produces, so every command this server
    reports matches what a human would run.
    """
    trees = stage2_trees()
    names = [tree.name for tree in trees]
    if source_dir:
        if "/" not in str(source_dir):
            by_name = [tree for tree in trees if tree.name == source_dir]
            if len(by_name) == 1:
                return by_name[0], None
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
            # An explicit declaration in scripts/ wins over the generic trainer:
            # only that accepted entry can carry the gate's N/A opt-ins, so a tree
            # whose trainer is runnable otherwise hides its own declaration
            # (#1028).  An undeclared script changes nothing.
            declares = (POST_HOC_MARKER.search(text) is not None
                        or NO_BATCH_MARKER.search(text) is not None)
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
            if ok and declares:
                accepted = path
                break
            if ok and accepted is None:
                accepted = path
    return accepted, verdicts


def _record_binding_drift(binding: Path, sid: Path, checkpoint: Path, source: Path,
                          manifest: Path, original: Exception) -> dict:
    """Record an infrastructure-only drift; candidate/checkpoint/SID must still match."""
    import json as _json
    from tools.stage2_runtime.archive_audit import sha256, source_hashes, imported_repo_sources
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
    from tools.stage2_runtime.archive_audit import sha256, validate_binding
    source = Path(run["source"])
    checkpoint = Path(run["result"]) / "rqvae_best.pth"
    binding = Path(run["result"]) / "archive_binding.json"
    try:
        # Never replace an existing invalid receipt with an apparent fresh pass.
        if create and not binding.exists():
            code = (
                "import sys; from tools.stage2_runtime.archive_audit import create_binding; "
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
    ``item_sids.trainer.json``.  A SID without a manifest is re-exported from the
    checkpoint before Stage 3 reads it.
    """
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.stage2_identity.export_policy import decide, manifest_path, read_manifest

    from tools.stage2_runtime.run_workspace import run_from_sid
    run = run_from_sid(REPO, sid)
    sid_sha = hashlib.sha256(sid.read_bytes()).hexdigest()
    manifest = read_manifest(sid)
    ran_check = False
    if manifest is None:
        tree = Path(run["source"]) if run else resolve_stage2_tree(sid.parent.name)[0]
        python = tree_python(tree) if tree is not None else PY3
        command = [python, "-m", "tools.stage2_identity.export_check",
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
    verdict = decide(sid_sha, manifest)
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
    from tools.stage2_runtime.run_workspace import persisted_run, run_from_sid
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




import re as _re
POST_HOC_MARKER = _re.compile(r"POST_HOC_ENTRYPOINT\s*=\s*True")
NO_BATCH_MARKER = _re.compile(r"DETERMINISM_NO_BATCH_CAPTURE\s*=\s*True")
