"""Issue #881: deterministic tar stream, zero-error restore, no archive in the repo."""
import hashlib
import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "RELEASE_TARBALL_CHECK.json").read_text())
MANIFEST = json.loads((REPO / "results/research/issue880/RELEASE_MANIFEST_V23.json").read_text())
spec = importlib.util.spec_from_file_location("verify_release_tarball", OUT / "verify_release_tarball.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)


def test_two_builds_are_byte_identical():
    first = MOD.build_tar(MANIFEST)
    second = MOD.build_tar(MANIFEST)
    assert first == second
    assert hashlib.sha256(first).hexdigest() == DATA["tar"]["sha256"] == DATA["tar"]["second_build_sha256"]
    assert len(first) == DATA["tar"]["bytes"]
    assert DATA["tar"]["deterministic"] is True and DATA["verdict"] == "DETERMINISTIC_MATCH"


def test_restore_matches_every_manifest_entry():
    stream = MOD.build_tar(MANIFEST)
    pairs, mtime_zero, uid_zero, meta_clean = MOD.restore(stream)
    assert mtime_zero and uid_zero and meta_clean
    restored = dict(pairs)
    expected = {e["path"]: e["sha256"] for e in MANIFEST["entries"]}
    assert len(pairs) == len(expected) == 379 == DATA["restore"]["extracted_files"]
    assert restored == expected
    assert DATA["restore"]["mismatched"] == [] and DATA["restore"]["extra_members"] == []
    assert DATA["restore"]["matched"] == 379
    digest = MOD.tree_digest(pairs)
    assert digest == DATA["restore"]["digest_recomputed"]
    assert digest == DATA["restore"]["digest_expected"]
    assert digest == MANIFEST["release_tree_digest"]


def test_members_sorted_and_metadata_fixed():
    stream = MOD.build_tar(MANIFEST)
    names = []
    import tarfile, io
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:") as tar:
        for m in tar:
            names.append(m.name)
            assert m.mtime == 0 and m.uid == 0 and m.gid == 0
            assert m.uname == "" and m.gname == "" and m.mode == 0o644
    assert names == sorted(names)
    assert names == [e["path"] for e in sorted(MANIFEST["entries"], key=lambda e: e["path"])]


def test_no_binary_archive_in_repository():
    assert DATA["tarball_written"] is False
    archives = [p for p in OUT.rglob("*") if p.is_file() and p.suffix in {".tar", ".gz", ".tgz"}]
    assert archives == [], archives
    assert not (OUT / "release.tar").exists()
