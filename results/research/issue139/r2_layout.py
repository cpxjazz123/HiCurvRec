"""The archive layout: one numbered directory per archived mechanism.

The owner's layout (2026-11-08): the bucket's first level is `01`, `02`, `03`, ...
and each of those holds exactly four things --

    <mechanism>/           the Stage 2 source that produced the identifier,
                           named after the mechanism itself
    item_sids.json         the identifier table
    rqvae_best.pth         the checkpoint that exported it
    recall.json            every key of the Stage 3 result

No issue names, no arm names, no nesting beyond that. What a number refers to is
recorded here, in a ledger that lives in the repository, so the bucket stays
anonymous while the provenance stays auditable; the checksums of every uploaded
file are in the ledger too, because the four-entry layout has no room for a
manifest.

    from r2_layout import Ledger
    ledger = Ledger()
    number = ledger.assign("TIGER_successor_entropy_curvature/9e1a7c3fc3e7")
    ledger.save()
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import select
import subprocess
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[3]
LEDGER_PATH = Path(__file__).resolve().parent / "r2_ledger.json"
RCLONE = Path("/home/wlia0047/bin/rclone")
BUCKET = "r2:genrec"
CREDENTIALS = REPO / "r2_apikey"

#: The six entries every numbered directory carries: the code folder carries the
#: mechanism's own name, so it is built per archive rather than fixed here.
SID = "item_sids.json"
CHECKPOINT = "rqvae_best.pth"
RECALL = "recall.json"
TRACE = "decode_trace.npz"
TRACE_TABLE = "decode_trace_table.csv"


def credentials() -> dict:
    raw = CREDENTIALS.read_text()

    def grab(label: str) -> str:
        match = re.search(re.escape(label) + r"\s*=\s*(\S+)", raw)
        if not match:
            raise SystemExit("r2_apikey is missing the line %r" % label)
        return match.group(1)

    return {"RCLONE_CONFIG_R2_TYPE": "s3", "RCLONE_CONFIG_R2_PROVIDER": "Cloudflare",
            "RCLONE_CONFIG_R2_ACCESS_KEY_ID": grab("Access Key ID"),
            "RCLONE_CONFIG_R2_SECRET_ACCESS_KEY": grab("Secret Access Key"),
            "RCLONE_CONFIG_R2_ENDPOINT": grab("S3 API"),
            "RCLONE_CONFIG_R2_REGION": "auto"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def rclone(args: list[str], timeout: int = 3600, *, text: bool = True,
           consume=None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(credentials())
    command = [str(RCLONE)] + args
    if consume is None:
        return subprocess.run(command, capture_output=True, text=text,
                              env=env, timeout=timeout)
    # Hash checkpoint bytes as they arrive, without retaining or copying the
    # complete object. Do not expose remote diagnostics, which may contain secrets.
    deadline = time.monotonic() + timeout
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          env=env) as process:
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                    raise subprocess.TimeoutExpired(command, timeout)
                block = os.read(process.stdout.fileno(), 1 << 20)
                if not block:
                    break
                consume(block)
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except BaseException:
            process.kill()
            process.wait()
            raise
        return subprocess.CompletedProcess(command, process.returncode, b"", b"")


class Ledger:
    """Number to identity, and the checksum of everything uploaded."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else LEDGER_PATH
        self.entries = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def number(self) -> int:
        used = [int(key) for key in self.entries if key.isdigit()] or [0]
        return max(used) + 1

    def assign(self, key: str) -> str:
        """The two-digit number for this key, allocated once."""
        for number, entry in self.entries.items():
            if entry.get("key") == key:
                return number
        number = "%02d" % self.number()
        self.entries[number] = {"key": key}
        return number

    def record(self, number: str, key: str, files: dict, extra: dict | None = None) -> None:
        """Record what this upload staged, without forgetting what earlier ones put there.

        The archive holds more than any single staging set: numbers 48/49/50 were
        uploaded tree-and-all and later re-recorded from the narrow four-piece
        view, and a replacing write left 33 objects with no checksum. Merging keeps
        every path that was ever recorded and lets a re-upload refresh its own.
        """
        entry = self.entries.get(number, {})
        merged = dict(entry.get("files", {}))
        merged.update(files)
        entry["key"] = key
        entry["files"] = merged
        if extra:
            entry.update(extra)
        self.entries[number] = entry

    def renumber(self, old: str, new: str) -> str:
        """Move a live number to a free one, and keep the trail of where it was.

        Used to close the gaps that withdrawals leave, so the shelf reads 01..NN
        without holes. Refuses a taken target and a retired source: overwriting a
        live number would destroy its record, and moving a retired one would put a
        withdrawn identity back on the shelf.
        """
        if not old.isdigit():
            raise RuntimeError("cannot renumber %r: only a live number moves" % old)
        if new in self.entries:
            raise RuntimeError("cannot renumber %s to %s: %s is already in the ledger" % (old, new, new))
        entry = self.entries.pop(old, None)
        if entry is None:
            raise RuntimeError("cannot renumber %s: the ledger has no such number" % old)
        entry.setdefault("renumbered_from", old)
        target = entry.get("target")
        if isinstance(target, str):
            entry["target"] = target.replace("/%s/" % old, "/%s/" % new, 1)
        self.entries[new] = entry
        return new

    def withdraw(self, number: str, note: str) -> str:
        """Take a number off the shelf and keep what it held, under W<number>.

        Withdrawal is for an entry that is not four-piece complete -- the files may
        all be there, but the recall belongs to a different SID. The number must not
        stay live (it would keep claiming a pairing it does not have) and must not be
        handed to a future mechanism, so the record moves to a 'W' key and keeps the
        checksums of what was deleted.
        """
        entry = self.entries.pop(number, None)
        if entry is None:
            raise SystemExit("cannot withdraw %s: the ledger has no such number" % number)
        retired = "W" + number
        suffix = 0
        while retired in self.entries:
            suffix += 1
            retired = "W%s_%d" % (number, suffix)
        record = dict(entry)
        record["retired"] = True
        record["withdrawn"] = True
        record["retired_from"] = number
        record["deleted_files"] = dict(entry.get("files", {}))
        record.pop("files", None)
        record["note"] = note
        self.entries[retired] = record
        return retired

    def remote_listing(self, number: str) -> list[tuple[str, int]]:
        """(path relative to the number, size) for every object under it."""
        done = rclone(["lsf", "%s/%s" % (BUCKET, number), "-R", "--files-only", "--format", "sp"])
        if done.returncode != 0:
            raise SystemExit("listing of %s failed: %s" % (number, (done.stderr or done.stdout)[-500:]))
        objects = []
        for line in done.stdout.splitlines():
            if not line.strip():
                continue
            size, relative = line.split(";", 1)
            objects.append((relative, int(size)))
        return objects

    def remote_bytes(self, number: str, relative: str) -> bytes:
        done = rclone(["cat", "%s/%s/%s" % (BUCKET, number, relative)], text=False)
        if done.returncode != 0:
            raise SystemExit("read of %s/%s failed: %s"
                             % (number, relative, (done.stderr or b"")[-300:]))
        return done.stdout

    def reconcile(self, number: str, *, listing=None, fetch=None,
                  dry_run: bool = False) -> dict:
        """Give every object in the bucket a checksum, and report the reverse gap.

        Returns the objects it added and the recorded paths the bucket does not
        have. Absent paths are reported, never deleted: the ledger is the record,
        and dropping a path because a listing came back short would destroy it.
        """
        listing = listing or self.remote_listing
        fetch = fetch or self.remote_bytes
        entry = self.entries.get(number, {})
        recorded = dict(entry.get("files", {}))
        objects = list(listing(number))
        names = [relative for relative, _ in objects]
        added = {}
        for relative, _size in objects:
            if relative in recorded:
                continue
            added[relative] = sha256_bytes(fetch(number, relative))
        if added and not dry_run:
            entry.setdefault("key", number)
            merged = dict(recorded)
            merged.update(added)
            entry["files"] = merged
            self.entries[number] = entry
        return {"added": added,
                "recorded_but_absent": sorted(p for p in recorded if p not in set(names))}

    def save(self) -> Path:
        self.path.write_text(json.dumps(self.entries, indent=2, sort_keys=True) + "\n")
        return self.path


def verify_upload(number: str, files: dict[str, str], *, runner=None,
                  require_table: bool = False) -> None:
    """Require the exact object set and hash every remote object's bytes.

    New Stage3 archives pass ``require_table=True``; the default keeps the
    historical five-piece verifier usable by old tools/tests.

    ``files`` is the staged path-to-SHA256 snapshot. Verification never repairs
    old numbers or reconciles extra objects into the ledger.
    """
    runner = rclone if runner is None else runner
    expected = set(files)
    top = {name.split("/", 1)[0] for name in expected}
    required = {SID, CHECKPOINT, RECALL, TRACE}
    if require_table:
        required.add(TRACE_TABLE)
    wanted = len(required) + 1  # the mechanism folder
    if (len(top) != wanted or not required <= expected
            or any(name in expected for name in top - required)):
        raise ValueError("staged archive has an unexpected first-level entry set")
    target = "%s/%s/" % (BUCKET, number)
    listed = runner(["lsf", target, "-R", "--files-only", "--format", "p"])
    if listed.returncode != 0:
        raise RuntimeError("remote listing failed for archive " + number)
    names = [name for name in listed.stdout.splitlines() if name]
    actual = set(names)
    if actual != expected or len(names) != len(actual):
        raise RuntimeError("remote object set differs from staged archive %s: missing=%s extra=%s"
                           % (number, sorted(expected - actual), sorted(actual - expected)))
    for relative in sorted(expected):
        digest = hashlib.sha256()
        done = runner(["cat", target + relative], text=False, consume=digest.update)
        if done.returncode != 0:
            raise RuntimeError("remote read failed for archive %s/%s" % (number, relative))
        if digest.hexdigest() != files[relative]:
            raise RuntimeError("remote SHA256 mismatch for archive %s/%s" % (number, relative))


def upload_directory(local: Path, number: str, *, dry_run: bool = False) -> str:
    target = "%s/%s/" % (BUCKET, number)
    command = ["copy", str(local), target, "--s3-no-check-bucket"]
    if dry_run:
        command.append("--dry-run")
    done = rclone(command)
    if done.returncode != 0:
        raise SystemExit("upload of %s failed" % number)
    return target
