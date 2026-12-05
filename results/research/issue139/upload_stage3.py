"""Archive one finished Stage 3 run into the numbered layout.

The rule (CLAUDE.md 6b): every time a Stage 3 run finishes, the six pieces are
archived together -- the Stage 2 code it used, the SID table, the checkpoint that
exported that table, the complete recall block, the decode-history trace, and its
compact derived table. The bucket's first level is a two-digit number and each
number holds exactly those six entries:

    r2:genrec/<NN>/<mechanism>/        complete bound source/config,
                                       stage2_source.tar.gz, archive_binding.json
    r2:genrec/<NN>/item_sids.json
    r2:genrec/<NN>/rqvae_best.pth
    r2:genrec/<NN>/recall.json         every key of test_final.json
    r2:genrec/<NN>/decode_trace.npz    per-sample decode history (issue139/decode_trace.py)
    r2:genrec/<NN>/decode_trace_table.csv  compact per-row derived table

What the number refers to, and the checksum of every uploaded file, goes into
`r2_ledger.json` beside this script.

    python3 results/research/issue139/upload_stage3.py F0
    python3 results/research/issue139/upload_stage3.py F0 --dry-run
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import io
import json

import numpy as np
import shutil
import sys
import tarfile
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent
REPO = RESEARCH.parents[2]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(REPO))

from tools.issue252.archive_audit import validate_binding  # noqa: E402
from tools.issue252.run_workspace import run_from_sid  # noqa: E402

from decode_trace import ensure_derived_table  # noqa: E402
from r2_layout import Ledger, sha256, upload_directory, verify_upload  # noqa: E402
from tools.stage4.target_identity import (  # noqa: E402
    TargetIdentityError, check_metrics_file, declared_target)

RESULTS = REPO / "results"
TREES = REPO / "stage2_RQ-VAE"
STAGE3_LOGS = RESULTS / "stage3_T5Train"
TRACE = "decode_trace.npz"
TRACE_TABLE = "decode_trace_table.csv"


def require_terminal_metrics(records: list[dict]) -> None:
    """Completion must come from the metrics stream, not from a log string."""
    terminal = records[-1].get("event") if records else None
    if terminal not in ("train_end", "test"):
        raise ValueError("Stage3 metrics stream has no final train_end/test event")


def _latest_test_final(arm: str) -> Path | None:
    """Resolve one exact completed run; never pick a generation by timestamp."""
    found = set()
    for name in (arm, arm.replace("/", "__")):
        flat = STAGE3_LOGS / name / "test_final.json"
        if flat.is_file():
            found.add(flat.resolve())
        found.update(path.resolve() for path in
                     (STAGE3_LOGS / name).glob("logs/*/*/test_final.json"))
    if len(found) > 1:
        raise ValueError("ambiguous Stage3 generations for " + arm)
    return next(iter(found), None)


def _select_test_final(arm: str, generation: str = "") -> Path | None:
    """Explicit generation selection for arms with several completed Stage3 runs.

    Ambiguity stays an error by default; a caller naming the generation pins the
    exact run directory (under the arm's own Stage3 root) so an old arm with
    multiple generations can still be archived without guessing a timestamp.
    """
    if not generation:
        return _latest_test_final(arm)
    arm_root = (STAGE3_LOGS / arm).resolve()
    candidates = [Path(generation), REPO / generation,
                  STAGE3_LOGS / arm / generation, arm_root / "logs" / generation]
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_file() and candidate.name == "test_final.json":
            final = candidate
        elif candidate.is_dir() and (candidate / "test_final.json").is_file():
            final = (candidate / "test_final.json").resolve()
        else:
            continue
        if not final.is_relative_to(arm_root):
            raise ValueError("generation outside the arm's Stage3 root: " + str(final))
        return final
    raise ValueError("generation not found under %s: %s" % (arm_root, generation))


def _drifted_receipt(binding: Path, sid: Path, checkpoint: Path, tree,
                     workdir: Path) -> tuple[dict, dict, dict, Path]:
    """Re-certify a binding whose infrastructure sources moved after the run.

    The candidate source snapshot and every identity (SID, checkpoint, export
    manifest, audit) must still match exactly; only the imported repository files
    may have drifted, and the per-file recorded/current pair is returned so the
    archive can carry the drift explicitly instead of silently passing.
    """
    from tools.issue252 import archive_audit

    receipt = json.loads(binding.read_text(encoding="utf-8"))
    source = Path(receipt["source_tree"]).resolve()
    repo = Path(receipt["repository"]).resolve()
    candidate = archive_audit.source_hashes(source)
    if receipt.get("candidate_sources") != candidate:
        raise ValueError("candidate source drift is not recoverable")
    infrastructure = archive_audit.imported_repo_sources(source, repo)
    recorded = receipt.get("infrastructure_sources", {})
    drift = {name: {"recorded": recorded.get(name), "current": infrastructure.get(name)}
             for name in sorted(set(recorded) | set(infrastructure))
             if recorded.get(name) != infrastructure.get(name)}
    if not drift:
        raise ValueError("binding rejected for a reason other than infrastructure drift")
    patched = json.loads(json.dumps(receipt))
    patched["infrastructure_sources"] = infrastructure
    patched.setdefault("checkpoint_provenance", {})["infrastructure_sources"] = infrastructure
    temporary = Path(workdir) / (".binding.drift.%s.json" % sha256(binding)[:12])
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(patched, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validated, sources = validate_binding(temporary, sid, checkpoint, tree)
    sources["archive_binding.json"] = Path(binding).resolve()
    return validated, sources, drift, temporary


def archive_key(arm: str, sid_path: Path) -> str:
    """The ledger key: the arm and the digest of the SID table it archived.

    A re-run of the same arm does not reproduce the SID (the codebook initialisation
    is not seeded), so keying by the arm name alone would overwrite the earlier
    archive and its recall the moment a second run finished. The digest makes the key
    name what it holds, and an identical SID still maps to the same number.
    """
    return "%s/%s" % (arm.replace("/", "__"), sha256(Path(sid_path))[:12])


def check_stage2_target(arm: str, sid: Path, repo: Path = REPO) -> dict:
    """Fail closed unless the Stage2 metrics name the candidate's declared target."""
    try:
        expected = declared_target(arm, repo)
        record = (Path(repo) / "results/stage2_RQ-VAE" / arm / "stage2_metrics"
                  / (sha256(sid) + ".json"))
        if not record.is_file():
            raise TargetIdentityError("missing Stage2 metrics record " + str(record),
                                      expected, None)
        check_metrics_file(record, expected, repo)
        return expected
    except TargetIdentityError as exc:
        receipt = (Path(repo) / "results/research/issue139/target_identity_failures"
                   / (arm.replace("/", "__") + "_" + sha256(sid)[:12] + ".json"))
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({
            "schema": "genrec.issue139.target_identity_failure/1",
            "arm": arm, "sid_sha256": sha256(sid),
            "expected": exc.expected, "actual": exc.actual, "error": str(exc),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise


def _required(path: Path, label: str) -> Path:
    if not path.is_file():
        raise ValueError("missing necessary %s: %s" % (label, path))
    return path


def _input_path(block: dict, field: str) -> Path:
    if not block.get(field):
        raise ValueError("Stage3 final record is missing input provenance: " + field)
    path = Path(block[field])
    return path.resolve() if path.is_absolute() else (REPO / path).resolve()


def _source_tar(path: Path, files: dict[str, Path]) -> None:
    """Stable tar order, metadata and gzip header; no source mtimes/UIDs leak in."""
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as bundle:
                for name, source in sorted(files.items()):
                    data = source.read_bytes()
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mode = 0o644
                    bundle.addfile(info, io.BytesIO(data))


def stage(arm: str, staging: Path, tree: Path | None = None,
          generation: str = "", allow_drift: bool = False) -> tuple[dict, str]:
    """Stage exactly six entries after verifying the actual Stage3 input generation.

    The final record names exact inputs; directory names, mtimes, nearby checkpoints
    and ``--tree`` never substitute for their source/checkpoint/SID identities.
    Missing provenance from old runs requires independent evidence, not guessing.
    ``generation`` pins one completed run for arms with several generations;
    ``allow_drift`` re-certifies a binding whose imported repository sources moved
    after the run, recording the per-file drift in the archive.
    """
    stage3 = _select_test_final(arm, generation)
    if stage3 is None:
        raise ValueError("missing necessary Stage3 test_final.json for " + arm)
    _required(stage3, "Stage3 test_final.json")
    block = json.loads(stage3.read_text(encoding="utf-8"))
    sid = _required(_input_path(block, "sid_path"), "SID")
    checkpoint = _required(_input_path(block, "stage2_checkpoint"), "Stage2 checkpoint")
    if block.get("sid_sha256") != sha256(sid):
        raise ValueError("Stage3 SID sha256 mismatch")
    if block.get("stage2_checkpoint_sha256") != sha256(checkpoint):
        raise ValueError("Stage3 checkpoint sha256 mismatch")
    check_stage2_target(arm, sid)
    binding = _required(_input_path(block, "archive_binding"), "archive binding")
    if block.get("archive_binding_sha256") != sha256(binding):
        raise ValueError("Stage3 archive binding sha256 mismatch")
    workdir = Path(staging).parent
    temporary_binding: Path | None = None
    try:
        receipt, sources = validate_binding(binding, sid, checkpoint, tree)
        drift = {}
    except ValueError as error:
        if not allow_drift or "executed source/config hashes mismatch" not in str(error):
            raise
        receipt, sources, drift, temporary_binding = _drifted_receipt(
            binding, sid, checkpoint, tree, workdir)
    if temporary_binding is not None:
        sources["archive_binding.json"] = binding
    if block.get("stage2_run_id") != receipt["run_id"]:
        raise ValueError("Stage3 Stage2 run identity mismatch")
    # Nested formal results carry a workspace identity in addition to the archive
    # receipt. Never infer their arm from the immediate parent named "result".
    result_root = (REPO / "results/stage2_RQ-VAE").resolve()
    if sid.is_relative_to(result_root):
        run = run_from_sid(REPO, sid)
        if run is not None:
            if arm != run["arm"]:
                raise ValueError("requested archive arm differs from immutable run arm")
            if (receipt["run_id"] != run["run_id"]
                    or Path(receipt["source_tree"]).resolve() != Path(run["source"])
                    or checkpoint != Path(run["result"]) / "rqvae_best.pth"):
                raise ValueError("archive inputs cross immutable run generations")
    evidence_key = "stage3_archive_evidence"
    if evidence_key in block:
        raise ValueError("refusing to overwrite existing final-test key: " + evidence_key)
    evidence = {}
    for name in ("HG_Rec.log", "training_metrics.jsonl"):
        path = _required(stage3.parent / name, "Stage3 " + name)
        data = path.read_bytes()
        if not data:
            raise ValueError("missing necessary nonempty Stage3 " + name)
        content = data.decode("utf-8")
        if name == "training_metrics.jsonl":
            records = [json.loads(line) for line in content.splitlines() if line.strip()]
            require_terminal_metrics(records)
        evidence[name] = {"content": content,
                          "sha256": hashlib.sha256(data).hexdigest()}
    block[evidence_key] = evidence
    trace_path = _required(stage3.parent / TRACE, "decode trace")
    trace = np.load(trace_path, allow_pickle=False)
    identity = json.loads(str(trace["identity_json"]))
    if identity.get("sid_sha256") != block["sid_sha256"]:
        raise ValueError("decode trace SID identity mismatch")
    checkpoint_expected = Path(block["best_checkpoint"]).resolve()
    if identity.get("checkpoint") != str(checkpoint_expected):
        raise ValueError("decode trace checkpoint identity mismatch")
    if identity.get("checkpoint_sha256") != sha256(checkpoint_expected):
        raise ValueError("decode trace checkpoint hash mismatch")
    if abs(float(identity.get("r10", -1)) - float(block["test_recall@10"])) > 1e-12:
        raise ValueError("decode trace recall differs from the final record")
    if int(identity.get("rank_mismatches", 1)) != 0:
        raise ValueError("decode trace does not reproduce the archived predictions")
    table_path = ensure_derived_table(trace_path)
    if not table_path.is_file() or table_path.stat().st_size == 0:
        raise ValueError("missing derived decode-trace table: " + str(table_path))
    staging = Path(staging)
    if staging.exists() and any(staging.iterdir()):
        raise ValueError("staging must be empty to preserve the six-entry layout")
    staging.mkdir(parents=True, exist_ok=True)
    code = staging / arm.replace("/", "__")
    code.mkdir()
    expected_sources = {
        **receipt["candidate_sources"], **receipt["infrastructure_sources"],
        **receipt["repository_configs"],
        "archive_binding.json": block["archive_binding_sha256"],
        "export_manifest.json": receipt["export_manifest"]["sha256"],
    }
    for name, source in sorted(sources.items()):
        destination = code / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if sha256(destination) != expected_sources[name]:
            raise ValueError("source changed while staging: " + name)
    # Archive the staged bytes, not mutable source files reread after copying.
    staged_sources = {name: code / name for name in sources}
    if drift:
        (code / "binding_drift.json").write_text(
            json.dumps({"schema": "genrec.issue139.binding_drift/1",
                        "binding": str(binding), "binding_sha256": sha256(binding),
                        "drift": drift}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        staged_sources["binding_drift.json"] = code / "binding_drift.json"
    _source_tar(code / "stage2_source.tar.gz", staged_sources)
    shutil.copy2(sid, staging / "item_sids.json")
    shutil.copy2(checkpoint, staging / "rqvae_best.pth")
    shutil.copy2(trace_path, staging / TRACE)
    shutil.copy2(table_path, staging / TRACE_TABLE)
    if sha256(staging / "item_sids.json") != block["sid_sha256"]:
        raise ValueError("SID changed while staging")
    if sha256(staging / "rqvae_best.pth") != block["stage2_checkpoint_sha256"]:
        raise ValueError("checkpoint changed while staging")
    (staging / "recall.json").write_text(
        json.dumps(block, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files = {str(path.relative_to(staging)): sha256(path)
             for path in sorted(staging.rglob("*")) if path.is_file()}
    if temporary_binding is not None:
        temporary_binding.unlink(missing_ok=True)
    return files, archive_key(arm, sid), drift


def ledger_key(key: str, generation: str) -> str:
    """One SID can produce several Stage3 generations; each archive is its own entry.

    Without an explicit generation the historical arm/SID key is kept, so a
    single-run arm is unchanged. With one, the generation is appended so a later
    run of the same SID never overwrites the earlier numbered archive.
    """
    tag = generation.strip().strip("/").replace("/", "__")
    return key if not tag else key + "@" + tag


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--tree", default="",
                        help="Exact executed Stage2 source tree; must match its "
                             "checkpoint-bound archive receipt")
    parser.add_argument("--generation", default="",
                        help="Exact Stage3 generation (run directory or test_final.json "
                             "under the arm's Stage3 root) for arms with several runs")
    parser.add_argument("--allow-binding-drift", action="store_true",
                        help="Re-certify a binding whose imported repository sources "
                             "moved after the run; the per-file drift is archived")
    parser.add_argument("--note", default="", help="Free-form ledger note")
    args = parser.parse_args()

    staging = RESEARCH / "_stage" / ("r2_arm_%s" % args.arm.replace("/", "__"))
    shutil.rmtree(staging, ignore_errors=True)
    try:
        files, key, drift = stage(args.arm, staging,
                                  Path(args.tree).resolve() if args.tree else None,
                                  args.generation, args.allow_binding_drift)
        lock_path = RESEARCH / "_stage" / "ledger.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = Ledger()
            number = ledger.assign(ledger_key(key, args.generation))
            if not args.dry_run:
                # Reserve the number before the network write: two concurrent
                # uploads must not both choose the same empty number.
                ledger.save()
        target = upload_directory(staging, number, dry_run=args.dry_run)
        if not args.dry_run:
            verify_upload(number, files, require_table=True)
        extra = {"arm": args.arm,
                 "recall_keys": sorted(json.loads((staging / "recall.json").read_text()))}
        if drift:
            extra["binding_drift"] = sorted(drift)
        if args.note:
            extra["note"] = args.note
        if not args.dry_run:
            with lock_path.open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                ledger = Ledger()
                ledger.record(number, ledger_key(key, args.generation), files, extra)
                ledger.save()
        else:
            ledger.record(number, ledger_key(key, args.generation), files, extra)
        print("%s: %d files, recall keys %d -> %s" % (
            args.arm, len(files), len(json.loads((staging / "recall.json").read_text())), target))
        print(("would upload to " if args.dry_run else "uploaded to ") + target)
    finally:
        if not args.keep:
            shutil.rmtree(staging, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
