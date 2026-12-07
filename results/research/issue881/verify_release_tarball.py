"""Issue #881: deterministic in-memory tar packing and restore check (read-only)."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MANIFEST = REPO / "results/research/issue880/RELEASE_MANIFEST_V23.json"
EXPECTED_DIGEST = "b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_tar(manifest: dict) -> bytes:
    buf = io.BytesIO()
    entries = sorted(manifest["entries"], key=lambda e: e["path"])
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for entry in entries:
            data = (REPO / entry["path"]).read_bytes()
            info = tarfile.TarInfo(entry["path"])
            info.size = len(data)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def restore(stream: bytes) -> tuple[list[tuple[str, str]], bool, bool, bool]:
    names, pairs = [], []
    mtime_zero = uid_zero = meta_clean = True
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:") as tar:
        for member in tar:
            names.append(member.name)
            data = tar.extractfile(member).read()
            pairs.append((member.name, sha256(data)))
            if member.mtime != 0:
                mtime_zero = False
            if member.uid != 0 or member.gid != 0:
                uid_zero = False
            if member.uname != "" or member.gname != "" or member.mode != 0o644:
                meta_clean = False
    return pairs, mtime_zero, uid_zero, meta_clean


def tree_digest(pairs: list[tuple[str, str]]) -> str:
    lines = "".join(f"{digest}  {path}\n" for path, digest in sorted(pairs))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def main() -> int:
    manifest = json.loads(MANIFEST.read_text())
    expected = {e["path"]: e["sha256"] for e in manifest["entries"]}
    stream = build_tar(manifest)
    stream2 = build_tar(manifest)
    pairs, mtime_zero, uid_zero, meta_clean = restore(stream)
    restored = dict(pairs)
    mismatched = [p for p, h in expected.items() if restored.get(p) != h]
    extra = [p for p in restored if p not in expected]
    recomputed = tree_digest(pairs)
    digest_match = recomputed == EXPECTED_DIGEST == manifest["release_tree_digest"]
    deterministic = stream == stream2
    verdict = "DETERMINISTIC_MATCH" if (
        deterministic and not mismatched and not extra and digest_match
        and mtime_zero and uid_zero and meta_clean
        and len(pairs) == manifest["counts"]["files"]) else "MISMATCH"
    payload = {
        "schema": "genrec.issue881.release_tarball_check/1",
        "manifest": {"path": str(MANIFEST.relative_to(REPO)), "sha256": sha256(MANIFEST.read_bytes()),
                     "files": manifest["counts"]["files"],
                     "release_tree_digest": manifest["release_tree_digest"]},
        "tar": {"format": "PAX", "bytes": len(stream), "sha256": sha256(stream),
                "second_build_sha256": sha256(stream2), "deterministic": deterministic},
        "restore": {"extracted_files": len(pairs), "matched": len(expected) - len(mismatched),
                    "mismatched": mismatched, "extra_members": extra,
                    "digest_recomputed": recomputed, "digest_expected": EXPECTED_DIGEST,
                    "digest_match": digest_match},
        "metadata": {"mtime_zero": mtime_zero, "uid_gid_zero": uid_zero,
                     "uname_gname_empty": meta_clean, "mode": "0644", "sorted": True},
        "verdict": verdict,
        "tarball_written": False,
    }
    (OUT / "RELEASE_TARBALL_CHECK.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "tar_bytes": len(stream), "tar_sha256": sha256(stream),
                      "deterministic": deterministic, "matched": len(expected) - len(mismatched),
                      "digest_match": digest_match}, indent=2))
    return 0 if verdict == "DETERMINISTIC_MATCH" else 1


if __name__ == "__main__":
    raise SystemExit(main())
