"""Issue #885: deterministic in-memory tar.gz of the 422-file final release (read-only)."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MANIFEST = REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
EXPECTED_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
EXPECTED_PDF = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_archive(manifest: dict) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for entry in sorted(manifest["entries"], key=lambda e: e["path"]):
            data = (REPO / entry["path"]).read_bytes()
            info = tarfile.TarInfo(entry["path"])
            info.size = len(data)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    gz = io.BytesIO()
    with gzip.GzipFile(fileobj=gz, mode="wb", compresslevel=9, mtime=0) as handle:
        handle.write(raw.getvalue())
    return gz.getvalue()


def restore(stream: bytes) -> tuple[list[tuple[str, str]], bool, bool, bool]:
    names, pairs = [], []
    mtime_zero = uid_zero = meta_clean = True
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:gz") as tar:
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
    stream, stream2 = build_archive(manifest), build_archive(manifest)
    pairs, mtime_zero, uid_zero, meta_clean = restore(stream)
    restored = dict(pairs)
    mismatched = [p for p, h in expected.items() if restored.get(p) != h]
    extra = [p for p in restored if p not in expected]
    bad_names = [n for n in restored if n.startswith("/") or ".." in Path(n).parts
                 or "__pycache__" in Path(n).parts or ".pytest_cache" in Path(n).parts]
    recomputed = tree_digest(pairs)
    pdf_ok = restored.get("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf") == EXPECTED_PDF
    deterministic = stream == stream2
    verdict = "DETERMINISTIC_MATCH" if (
        deterministic and not mismatched and not extra and not bad_names and pdf_ok
        and mtime_zero and uid_zero and meta_clean
        and recomputed == EXPECTED_DIGEST == manifest["final_release_tree_digest"]
        and len(pairs) == manifest["counts"]["files"]) else "MISMATCH"
    payload = {
        "schema": "genrec.issue885.release_tarball_check_final/1",
        "manifest": {"path": str(MANIFEST.relative_to(REPO)), "sha256": sha256(MANIFEST.read_bytes()),
                     "files": manifest["counts"]["files"],
                     "final_release_tree_digest": manifest["final_release_tree_digest"]},
        "archive": {"format": "tar.gz (PAX, gzip mtime=0)", "bytes": len(stream),
                    "sha256": sha256(stream), "second_build_sha256": sha256(stream2),
                    "deterministic": deterministic},
        "restore": {"extracted_files": len(pairs), "matched": len(expected) - len(mismatched),
                    "mismatched": mismatched, "extra_members": extra,
                    "bad_member_paths": bad_names,
                    "digest_recomputed": recomputed, "digest_expected": EXPECTED_DIGEST,
                    "digest_match": recomputed == EXPECTED_DIGEST,
                    "pdf_sha256": restored.get("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")},
        "metadata": {"mtime_zero": mtime_zero, "uid_gid_zero": uid_zero,
                     "uname_gname_empty": meta_clean, "mode": "0644", "sorted": True},
        "verdict": verdict,
        "tarball_written": False,
    }
    (OUT / "RELEASE_TARBALL_CHECK_FINAL.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "archive_bytes": len(stream), "archive_sha256": sha256(stream),
                      "deterministic": deterministic, "restored": len(pairs),
                      "matched": len(expected) - len(mismatched), "digest_match": payload["restore"]["digest_match"],
                      "pdf_ok": pdf_ok}, indent=2))
    return 0 if verdict == "DETERMINISTIC_MATCH" else 1


if __name__ == "__main__":
    raise SystemExit(main())
