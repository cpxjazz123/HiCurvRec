"""Issue #885: deterministic 422-file tar.gz, exact restore and no archive in the repo."""
import hashlib
import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "RELEASE_TARBALL_CHECK_FINAL.json").read_text())
MANIFEST = json.loads((REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
spec = importlib.util.spec_from_file_location("verify_release_tarball_final",
                                              OUT / "verify_release_tarball_final.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)


def test_two_builds_are_byte_identical():
    first, second = MOD.build_archive(MANIFEST), MOD.build_archive(MANIFEST)
    assert first == second
    assert hashlib.sha256(first).hexdigest() == DATA["archive"]["sha256"] == DATA["archive"]["second_build_sha256"]
    assert len(first) == DATA["archive"]["bytes"]
    assert DATA["archive"]["deterministic"] is True and DATA["verdict"] == "DETERMINISTIC_MATCH"
    assert DATA["manifest"]["files"] == 422 and len(MANIFEST["entries"]) == 422


def test_restore_matches_all_422_entries():
    stream = MOD.build_archive(MANIFEST)
    pairs, mtime_zero, uid_zero, meta_clean = MOD.restore(stream)
    assert mtime_zero and uid_zero and meta_clean
    restored = dict(pairs)
    expected = {e["path"]: e["sha256"] for e in MANIFEST["entries"]}
    assert len(pairs) == len(expected) == 422 == DATA["restore"]["extracted_files"]
    assert restored == expected
    assert DATA["restore"]["mismatched"] == [] and DATA["restore"]["extra_members"] == []
    assert DATA["restore"]["matched"] == 422
    digest = MOD.tree_digest(pairs)
    assert digest == "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
    assert digest == DATA["restore"]["digest_recomputed"] == DATA["restore"]["digest_expected"]
    assert digest == MANIFEST["final_release_tree_digest"]
    assert restored["results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"] == \
        "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"


def test_member_paths_and_metadata():
    stream = MOD.build_archive(MANIFEST)
    import io
    import tarfile
    names = []
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:gz") as tar:
        for m in tar:
            names.append(m.name)
            assert not m.name.startswith("/") and ".." not in Path(m.name).parts
            assert "__pycache__" not in Path(m.name).parts and ".pytest_cache" not in Path(m.name).parts
            assert m.mtime == 0 and m.uid == 0 and m.gid == 0
            assert m.uname == "" and m.gname == "" and m.mode == 0o644
    assert names == sorted(names)
    assert names == [e["path"] for e in sorted(MANIFEST["entries"], key=lambda e: e["path"])]
    assert DATA["restore"]["bad_member_paths"] == []


def test_no_archive_written():
    assert DATA["tarball_written"] is False
    archives = [p for p in OUT.rglob("*") if p.is_file() and
                (p.name.endswith(".tar") or p.name.endswith(".tar.gz") or p.name.endswith(".tgz"))]
    assert archives == [], archives
