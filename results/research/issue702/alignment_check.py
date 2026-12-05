#!/usr/bin/env python3
"""Issue #702 verification: per-item Guided attribute first codes.

The load-bearing question is whether the frozen NPZ table read by the trainer,
the training subset's first codes and the real export/reload first column all
equal an independent §3.3 trie-merge reference built from the raw category
records by explicit item id.  This check never uses the candidate builder's
output as the expected value; it builds its own trie merge from the specification.
"""
from __future__ import annotations

import hashlib
import html
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "b2670a28f2f86a014b0fdc4af2b5279799add841"
BUCKET_PATH = REPO / "results/research/issue354/guided_sid_buckets.npz"
ATTR_PATH = REPO / "dataset/Amazon_2018_Instruments/metadata.attributes.jsonl"
TRAIN_PATH = REPO / "results/stage0_build_parquet_2018/train.parquet"
EMBEDDING_PATH = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
RUNS = REPO / "results/stage2_RQ-VAE/_runs"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_guided_rq/alignment")
MD = "reprodce_data/md/05_GuidedSID.md"
SOURCES = "reprodce_data/SOURCES.md"
BUDGET = 255
BEHAVIORS: list[dict] = []


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path for path in tree.rglob("*.py")
        if "__pycache__" not in path.parts and "tests" not in path.parts
    )
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _candidate() -> dict:
    config_path = TREE / "config/train_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", TREE_REL],
        text=True).strip()
    return {
        "arm": "TIGER_2018_guided_rq",
        "tree": TREE_REL,
        "commit": commit,
        "source_digest": _source_digest(TREE),
        "config_sha256": _sha256(config_path),
        "config": config,
        "config_path": str(config_path),
    }


def _add(name: str, given: str, reference: str, candidate: str,
         error: float, threshold: float, passed: bool, **extra) -> None:
    payload = {
        "name": name,
        "input": given,
        "reference": reference,
        "candidate": candidate,
        "max_abs_error": float(error),
        "threshold": float(threshold),
        "passed": bool(passed),
        "artifact": "results/research/issue702/REPORT.md",
    }
    payload.update(extra)
    BEHAVIORS.append(payload)
    print(("[PASS] " if passed else "[FAIL] ") + name)


def _normalise(segment: str) -> str:
    return html.unescape(str(segment)).strip()


def load_records():
    """item id -> normalised full category path, joined by the explicit item field."""
    by_item: dict[int, tuple[str, ...]] = {}
    rows = []
    with ATTR_PATH.open() as handle:
        for line in handle:
            record = json.loads(line)
            raw = record.get("item")
            if raw is None:
                raise ValueError("attribute record has no item field")
            item = int(str(raw).split(":")[-1])
            if item in by_item:
                raise ValueError(f"duplicate item id {item}")
            path = tuple(_normalise(x) for x in (record.get("category") or []))
            by_item[item] = path
            rows.append((item, path))
    return by_item, rows


def _initial_buckets(freq: Counter):
    all_paths = set(freq)
    has_child = set()
    for path in all_paths:
        for depth in range(1, len(path)):
            has_child.add(path[:depth])
    buckets = []
    for path, count in freq.items():
        pos = path if path in has_child else path[:-1]
        buckets.append({"pos": pos, "path": path, "members": {path},
                        "freq": count})
    return buckets


def _under_paths(freq: Counter):
    under: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for path in freq:
        for depth in range(len(path) + 1):
            under.setdefault(path[:depth], set()).add(path)
    return under


def _promote(buckets, under) -> bool:
    changed = False
    for depth in range(16, 0, -1):
        for bucket in buckets:
            pos = bucket["pos"]
            if not pos or len(pos) != depth:
                continue
            candidates = [b for b in buckets
                          if b["members"] & under.get(pos, set())]
            if len(candidates) == 1:
                bucket["pos"] = pos[:-1]
                changed = True
    return changed


def _merge(freq: Counter):
    buckets = _initial_buckets(freq)
    under = _under_paths(freq)
    while len(buckets) > BUDGET:
        _promote(buckets, under)
        groups: dict[tuple[str, ...], list[int]] = {}
        for index, bucket in enumerate(buckets):
            groups.setdefault(bucket["pos"], []).append(index)
        best = None
        for pos, kids in groups.items():
            if len(kids) < 2:
                continue
            ordered = sorted(kids, key=lambda i: (buckets[i]["freq"], buckets[i]["path"]))
            score = (buckets[ordered[0]]["freq"], pos)
            if best is None or score < best[0]:
                best = (score, pos, ordered)
        if best is not None:
            _, pos, ordered = best
            a, b = ordered[:2]
            merged = {"pos": pos, "path": pos,
                      "members": buckets[a]["members"] | buckets[b]["members"],
                      "freq": buckets[a]["freq"] + buckets[b]["freq"]}
            for index in sorted((a, b), reverse=True):
                buckets.pop(index)
            buckets.append(merged)
        elif not _promote(buckets, under):
            break
    buckets.sort(key=lambda b: (b["path"], min(b["members"])))
    code_of: dict[tuple[str, ...], int] = {}
    for index, bucket in enumerate(buckets):
        for member in bucket["members"]:
            code_of[member] = index + 1
    return buckets, code_of


def independent_reference(train_ids, all_paths):
    freq = Counter()
    for item in train_ids:
        path = all_paths.get(int(item), ())
        if path:
            freq[path] += 1
    buckets, code_of = _merge(freq)
    item_codes = np.array([0 if not all_paths.get(i, ()) else
                           (code_of.get(all_paths[i]) or _fallback(all_paths[i], freq, code_of))
                           for i in range(len(all_paths))], dtype=np.int64)
    return {
        "freq": freq,
        "buckets": buckets,
        "code_of": code_of,
        "item_codes": item_codes,
    }


def _fallback(path, freq, code_of):
    fit_paths = sorted(freq)
    for depth in range(len(path), 0, -1):
        prefix = path[:depth]
        candidates = [p for p in fit_paths if p[:depth] == prefix]
        if candidates:
            aggregate: dict[int, int] = {}
            for member in candidates:
                value = code_of[member]
                aggregate[value] = aggregate.get(value, 0) + freq[member]
            return min(aggregate, key=lambda value: (-aggregate[value], value))
    return 0


def check_reference():
    all_paths, rows = load_records()
    train = pd.read_parquet(TRAIN_PATH)
    train_ids = np.unique(train["target"].to_numpy(dtype=np.int64))
    loaded = np.load(BUCKET_PATH, allow_pickle=True)
    loaded_codes = loaded["buckets"].astype(np.int64)
    loaded_reps = loaded["codes"]
    loaded_counts = loaded["counts"].astype(np.int64)

    reference = independent_reference(train_ids, all_paths)
    expected = reference["item_codes"]
    mismatch = np.flatnonzero(expected != loaded_codes)
    membership_ok = True
    for code in range(1, BUDGET + 1):
        expected_items = set(np.flatnonzero(expected == code).tolist())
        loaded_items = set(np.flatnonzero(loaded_codes == code).tolist())
        membership_ok = membership_ok and expected_items == loaded_items
    ref_reps = np.array([b["path"] for b in reference["buckets"]], dtype=object)
    ref_counts = np.array([b["freq"] for b in reference["buckets"]], dtype=np.int64)
    passed = (len(rows) == len(all_paths) == 9922
              and mismatch.size == 0
              and membership_ok
              and np.array_equal(ref_counts, loaded_counts)
              and np.array_equal(ref_reps, loaded_reps))
    first = None if mismatch.size == 0 else (int(mismatch[0]), int(expected[mismatch[0]]),
                                             int(loaded_codes[mismatch[0]]))
    _add(
        "independent_full_path_trie_matches_loaded_table",
        "9,922 frozen item ids; explicit item-field join to category paths; "
        "training-side unique target ids for frequencies",
        "independent §3.3 same-parent bottom-up trie merge (budget 255, reserved 0), "
        "terminal internal nodes, unseen-path longest-prefix frequency fallback and "
        "fixed lexicographic ties; never calls the candidate builder",
        f"items={len(rows)}; mismatched ids={mismatch.size}; "
        f"first mismatch={first}; membership exact={membership_ok}; "
        f"representatives exact={np.array_equal(ref_reps, loaded_reps)}; "
        f"counts exact={np.array_equal(ref_counts, loaded_counts)}; "
        f"nonempty={int((expected > 0).sum())}/{len(expected)}",
        float(mismatch.size), 0.0, passed,
        input_sha256={"attributes": _sha256(ATTR_PATH), "train": _sha256(TRAIN_PATH),
                      "buckets": _sha256(BUCKET_PATH)},
    )


def check_swap_counterexample():
    records = [("i:0", ("A",)), ("i:1", ("B",)), ("i:2", ("C",))]
    swapped = [records[1], records[0], records[2]]

    def row_order_codes(rows):
        return {item: index for index, (item, _) in enumerate(rows)}

    def item_codes(rows):
        return {item: {"A": 0, "B": 1, "C": 2}[path[0]] for item, path in rows}

    row_original = row_order_codes(records)
    row_swapped = row_order_codes(swapped)
    id_original = item_codes(records)
    id_swapped = item_codes(swapped)
    passed = (row_original["i:0"] != row_swapped["i:0"]
              and id_original == id_swapped)
    _add(
        "row_order_swap_is_detected_by_explicit_item_join",
        "three in-memory records; swap two records of different categories",
        "a row-order implementation changes item i:0's code, while an explicit "
        "item-id join is invariant; frozen data is not modified",
        f"row-order i:0 {row_original['i:0']} -> {row_swapped['i:0']}; "
        f"explicit-join equal={id_original == id_swapped}",
        0.0, 0.0, passed,
    )


def check_training_subset():
    all_paths, _ = load_records()
    train = pd.read_parquet(TRAIN_PATH)
    train_ids = np.unique(train["target"].to_numpy(dtype=np.int64))
    reference = independent_reference(train_ids, all_paths)["item_codes"]
    loaded = np.load(BUCKET_PATH, allow_pickle=True)["buckets"].astype(np.int64)
    bucket_train = loaded[train_ids]
    expected_train = reference[train_ids]
    mismatch = np.flatnonzero(bucket_train != expected_train)
    _add(
        "real_training_subset_first_codes_match",
        "the trainer's actual unique target ids and its bucket_all[train_ids] indexing",
        "independent per-item first codes for the same ids",
        f"train ids={len(train_ids)}; mismatched={mismatch.size}; "
        f"first={None if mismatch.size == 0 else int(mismatch[0])}",
        float(mismatch.size), 0.0, mismatch.size == 0,
    )


def _newest_checkpoint():
    candidates = sorted(RUNS.glob("*/TIGER_2018_guided_rq/result/rqvae_best.pth"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def check_real_export():
    sys.path.insert(0, str(TREE))
    from model.model import RQVAE
    import train_rqvae as trainer

    checkpoint = _newest_checkpoint()
    if checkpoint is None:
        _add("real_export_and_reload_first_column_match",
             "newest Guided Stage2 checkpoint", "export first column equals the loaded table",
             "no checkpoint found", 0.0, 0.0, False)
        return
    all_paths, _ = load_records()
    loaded = np.load(BUCKET_PATH, allow_pickle=True)["buckets"].astype(np.int64)
    buckets = torch.from_numpy(loaded)
    embeddings = torch.from_numpy(np.load(EMBEDDING_PATH)).float()
    config = trainer._tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1], distance=trainer.DISTANCE)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state["state_dict"])
    model.eval()
    with torch.no_grad():
        tokens = model.get_indices(embeddings, first_codes=buckets).cpu().numpy()
    first_ok = np.array_equal(tokens[:, 0], loaded)
    sid = trainer._extend_collisions(tokens, list(config.codebook_size))
    sid_ok = np.array_equal(sid[:, 0], loaded)

    reloaded = RQVAE(config, in_dim=embeddings.shape[1], distance=trainer.DISTANCE)
    reloaded.load_state_dict(state["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        reloaded_tokens = reloaded.get_indices(embeddings, first_codes=buckets).cpu().numpy()
    reload_ok = (np.array_equal(reloaded_tokens, tokens)
                 and np.array_equal(reloaded_tokens[:, 0], loaded))
    _add(
        "real_export_and_reload_first_column_match",
        f"newest Guided checkpoint {checkpoint.relative_to(REPO)} and the actual "
        "get_indices/_extend_collisions export path on all 9,922 embeddings",
        "the exported SID first column and the same-weight reloaded first column "
        "equal the frozen loaded bucket array item by item",
        f"checkpoint={checkpoint.relative_to(REPO)}; export first exact={first_ok}; "
        f"extended SID first exact={sid_ok}; reload exact={reload_ok}",
        0.0, 0.0, first_ok and sid_ok and reload_ok,
        checkpoint=str(checkpoint),
    )


def check_regressions():
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", f"{TREE_REL}/tests", "-q"],
        cwd=REPO, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_696_to_701_suite",
        "full candidate test suite from the repository root",
        "all tests pass",
        tail, 0.0, 0.0, passed,
        command=f"{sys.executable} -m pytest {TREE_REL}/tests -q (cwd=repo root)",
    )


def check_isolation():
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT,
         "--", TREE_REL], text=True).strip().splitlines()
    _add(
        "no_candidate_source_change_required",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "verification-only issue; no candidate source edit if the checks pass",
        ", ".join(changed) if changed else "(none)",
        0.0, 0.0, not changed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_reference()
    check_swap_counterexample()
    check_training_subset()
    check_real_export()
    check_regressions()
    check_isolation()

    failed = [behavior["name"] for behavior in BEHAVIORS if not behavior["passed"]]
    verdict = "ALIGNED" if not failed else "MISALIGNED"
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "candidate": candidate,
        "reference": {
            "id": "arXiv:2609.22227v1",
            "artifacts": [
                {"path": MD, "sha256": _sha256(REPO / MD)},
                {"path": SOURCES, "sha256": _sha256(REPO / SOURCES)},
            ],
            "equations": "section 3.3 and Appendix A: normalised full-path "
                         "frequency trie, bottom-up same-parent low-frequency "
                         "merge, reserved 0 and longest-prefix fallback",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/train_rqvae.py",
            "candidate_lines": "354-355, 541-543",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue702/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue702.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
