"""Re-export a SID from its saved checkpoint and record whether they agree.

The trainer used to export the SID from the live in-memory module.  A fresh load
of the same weights can rotate near-tie items, which changes the table -- and with
it the downstream recall -- while leaving no trace.  This check closes that gap:
it loads the checkpoint from disk in this process, runs the tree's own export
entry (``model.get_indices``), compares the first three tokens item by item, and
writes ``export_manifest.json`` beside the SID.

Stage 3 reads that manifest and refuses a table the checkpoint does not
reproduce (see :mod:`export_policy`).  The check is read-only apart from the
manifest: a mismatch is reported, never silently repaired, because rewriting the
table would invalidate every measurement already taken on it.

    /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m \
        tools.stage2_identity.export_check --sid results/stage2_RQ-VAE/<ARM>/item_sids.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from tools.stage2_identity.export_contract import check_export_module

REPO = Path(__file__).resolve().parents[2]
#: The current dataset is the 2018 build (CLAUDE.md 3a/12); the 2023 output/ tree
#: remains only for the historical arms.
EMBEDDINGS = REPO / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_tree(arm: str, repo: Path = REPO) -> Path | None:
    """Where the Stage 2 source of this arm lives, in the order the repo moved it."""
    candidates = [repo / "stage2_RQ-VAE" / arm,
                  repo / "stage2_RQ-VAE" / "reproduce" / arm]
    for pattern in (f"stage2_RQ-VAE/_archive/{arm}",
                    f"stage2_RQ-VAE/baseline/{arm}"):
        candidates.extend(sorted(repo.glob(pattern)))
    for candidate in candidates:
        if (candidate / "train_rqvae.py").is_file():
            return candidate
    return None


def _purge_tree_modules() -> None:
    """Drop the packages a previous tree imported, or the next one reuses them."""
    for name in list(sys.modules):
        if name in ("model", "distances", "losses") or name.startswith(
                ("model.", "distances.", "losses.")):
            del sys.modules[name]


def _load_trainer(tree: Path):
    _purge_tree_modules()
    while str(tree) in sys.path:
        sys.path.remove(str(tree))
    sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(
        "export_check_trainer_" + tree.name, tree / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_export_adapter(tree: Path):
    """Return the tree's frozen-prefix export adapter.

    The adapter is tree-owned (``v60_export.py``, ``v61_export.py``,
    ``v62_export.py`` or ``v63_export.py``) and is loaded after the trainer so it can reuse the
    tree's own wiring.  A tree whose trainer imports a versioned
    wiring/exports module MUST provide one; silently falling back to plain
    ``RQVAE.get_indices`` is the issue #1153 failure mode.
    """
    candidates = [Path(tree) / "v60_export.py", Path(tree) / "v61_export.py",
                  Path(tree) / "v62_export.py", Path(tree) / "v63_export.py"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        source = (Path(tree) / "train_rqvae.py").read_text(encoding="utf-8", errors="ignore")
        if any(marker in source for marker in
               ("v61_wiring", "v61_export", "v62_wiring", "v62_export",
                "v63_wiring", "v63_export")):
            raise RuntimeError(
                f"{Path(tree).name} declares a versioned frozen-prefix adapter but none is present")
        return None
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(
        "export_adapter_" + Path(tree).name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_frozen(adapter, tokens):
    """Normalize the v60 ``assert_frozen_l1`` and v61 ``assert_frozen_l12`` APIs."""
    if hasattr(adapter, "assert_frozen_l12"):
        return adapter.assert_frozen_l12(tokens)
    if hasattr(adapter, "assert_frozen_l1"):
        return adapter.assert_frozen_l1(tokens)
    raise RuntimeError("export adapter has neither assert_frozen_l1 nor assert_frozen_l12")


def _build_model(tree: Path, trainer, n_items: int, features=None):
    import importlib

    import numpy as np
    package = sys.modules.get("model") or importlib.import_module("model")
    config = trainer._tokenizer_config()
    adapter = _load_export_adapter(tree)
    if adapter is not None:
        return adapter.ExportRQVAE(config, in_dim=768)
    if hasattr(package, "MixedRQVAE"):
        import torch
        kwargs = {"in_dim": 768, "curvature": float(getattr(trainer, "CURVATURE", 1.0))}
        if getattr(trainer, "ALPHA_MODE", "") == "codebook":
            kwargs["code_alpha_mode"] = True
        if "role_weights" in package.MixedRQVAE.__init__.__code__.co_varnames:
            role_module = sys.modules["model.role_geometry"]
            roles = role_module.load_role_table(trainer.ROLE_TABLE, trainer.ROLE_TABLE_SHA256)
            train_frame = __import__("pandas").read_parquet(trainer.TRAIN_FILE)
            train_ids = np.unique(train_frame["target"].to_numpy(dtype=np.int64)).tolist()
            weights, _ = role_module.build_weights(trainer.ROLE_MODE, n_items, roles, train_ids)
            kwargs["role_weights"] = weights
            kwargs["geometry_scales"] = tuple(getattr(trainer, "GEOMETRY_SCALES", (1.0, 1.0, 1.0)))
        return package.MixedRQVAE(config, **kwargs)
    kwargs = {"in_dim": 768}
    if features is not None and "graph_features" in inspect.signature(package.RQVAE.__init__).parameters:
        kwargs["graph_features"] = features
    return package.RQVAE(config, **kwargs)


def _sid_payload(rows) -> dict:
    return {str(index): [int(value) for value in row] for index, row in enumerate(rows)}


def agreement(tokens, expected):
    """How the current exported table agrees with the checkpoint's tokens.

    Returns ``(same_l1, same_l3, differing_items)``. ``differing_items`` always
    counts the table that is on disk now, so a table that was rewritten from the
    checkpoint differs on no item, while the trainer's own table difference is
    kept separately as ``original_differing_items``.
    """
    import numpy as np

    tokens = np.asarray(tokens)
    expected = np.asarray(expected)
    same_l1 = float((tokens[:, 0] == expected[:, 0]).mean())
    same_l3 = float((tokens[:, :3] == expected).all(axis=1).mean())
    return same_l1, same_l3, int(round((1 - same_l3) * tokens.shape[0]))


def prepare_model_inputs(trainer, signature, payload, vectors):
    """Standardise the semantic input and load any extra tensors the model needs.

    FlexCode's ``get_indices(sem, col, pop)`` needs the collaborative matrix and
    item popularity, and its semantic input is standardised with the statistics
    stored in the checkpoint.  A signature that names an input the tree cannot
    load refuses rather than silently inferring from the wrong tensor.
    """
    import numpy as np
    import torch

    stats = payload.get("flexcode", {}).get("input_stats") \
        if isinstance(payload, dict) and isinstance(payload.get("flexcode"), dict) else None
    if stats:
        raw = vectors.numpy()
        vectors = torch.from_numpy(
            ((raw - np.asarray(stats["semantic_mean"], dtype=np.float32))
             / np.asarray(stats["semantic_std"], dtype=np.float32)).astype(np.float32))
    extra = {}
    if "col" in signature:
        if not hasattr(trainer, "load_collaborative"):
            raise SystemExit("the model needs collaborative inputs but the tree has no loader")
        col = np.asarray(trainer.load_collaborative(), dtype=np.float32)
        if stats:
            col = ((col - np.asarray(stats["collaborative_mean"], dtype=np.float32))
                   / np.asarray(stats["collaborative_std"], dtype=np.float32))
        extra["col"] = torch.from_numpy(col.astype(np.float32))
    if "pop" in signature:
        if not hasattr(trainer, "item_popularity"):
            raise SystemExit("the model needs popularity inputs but the tree has no loader")
        extra["pop"] = torch.from_numpy(
            np.asarray(trainer.item_popularity(), dtype=np.float32))
    return vectors, extra


def infer_tokens(model, vectors, kwargs: dict, device) -> "np.ndarray":
    """Token inference that tolerates host-index ``item_ids`` surfaces.

    The GPU arange is the project convention, but an offline tokenizer (the
    GAOQ checkpoint of Issue #842) reads item ids as host indices.  The typed
    fallback keeps the GPU path for gradient models and never hides a real
    inference failure: only ``TypeError`` triggers the host retry.
    """
    import numpy as np
    import torch

    def _as_numpy(value):
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value, dtype=np.int64)

    with torch.no_grad():
        try:
            return _as_numpy(model.get_indices(vectors.to(device), **kwargs))
        except TypeError:
            if "item_ids" not in kwargs:
                raise
            kwargs = dict(kwargs)
            kwargs["item_ids"] = kwargs["item_ids"].cpu()
            return _as_numpy(model.get_indices(vectors.to(device), **kwargs))


def load_into_model(model, state) -> None:
    """Load the checkpoint, tolerating only the aliases the model declares.

    Some tokenizers keep compatibility aliases beside their canonical weights
    (FlexCode writes ``encoder.mlp.*`` / ``rq.levels.*`` aliases).  The keys the
    model itself returns from ``semantic_aliases()`` are not an export mismatch;
    every other unexpected key, and every missing key, still refuses.
    """
    missing, unexpected = model.load_state_dict(state, strict=False)
    aliases = set(model.semantic_aliases()) if hasattr(model, "semantic_aliases") else set()
    unexpected = [name for name in unexpected if name not in aliases]
    if missing or unexpected:
        raise SystemExit("checkpoint does not fit this tree's model: "
                         f"missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")


def check(tree: Path, checkpoint: Path, sid: Path,
          embeddings: Path = EMBEDDINGS, rewrite: bool = False) -> dict:
    """Re-export and compare; returns the manifest that goes beside the SID.

    ``rewrite=True`` replaces ``item_sids.json`` with the checkpoint's own table
    when the two disagree, keeping the trainer's table beside it as
    ``item_sids.trainer.json``.  Stage 3 uses this for a fresh run: the framework
    owns the export (CLAUDE.md 66), so the table Stage 3 reads must be the one the
    checkpoint produces, and the manifest records both digests.
    """
    import numpy as np
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vectors = torch.from_numpy(np.load(embeddings).astype(np.float32))
    trainer = _load_trainer(tree)
    adapter = _load_export_adapter(tree)
    if adapter is not None and hasattr(adapter, "ExportRQVAE"):
        check_export_module(adapter)
    model = _build_model(tree, trainer, len(vectors), features=vectors)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["state_dict"] if "state_dict" in payload else payload
    load_into_model(model, state)
    model.to(device).eval()
    signature = inspect.signature(model.get_indices).parameters
    vectors, extra_inputs = prepare_model_inputs(trainer, signature, payload, vectors)
    kwargs = {name: value.to(device) for name, value in extra_inputs.items()}
    if "item_ids" in signature:
        kwargs["item_ids"] = torch.arange(len(vectors), dtype=torch.long, device=device)
    if "first_codes" in signature:
        # Guided SID forces level 0 from the frozen attribute buckets. A plain
        # re-export would compare unguided argmin tokens against the trainer's
        # guided table and rewrite it, silently destroying the mechanism
        # (issue #945).
        buckets_path = REPO / "results/research/issue354/guided_sid_buckets.npz"
        if buckets_path.is_file():
            buckets = np.load(buckets_path)["buckets"].astype(np.int64)
            kwargs["first_codes"] = torch.from_numpy(buckets).to(device)
    tokens = infer_tokens(model, vectors, kwargs, device)
    if adapter is not None:
        _assert_frozen(adapter, tokens)

    exported = json.loads(Path(sid).read_text(encoding="utf-8"))
    expected = np.array([[int(v) for v in exported[str(i)][:3]] for i in range(len(exported))])
    same_l1, same_l3, differing = agreement(tokens, expected)
    original_differing = differing
    rewritten = False
    original_sid_sha = sha256_of(sid)
    if differing and rewrite:
        extend = getattr(trainer, "_extend_collisions", None)
        sizes = list(config_sizes(trainer))
        if hasattr(model, "export_sid"):
            # CLCS adapters must preserve their four-code suffix path.  Falling
            # back to the raw three-token table would silently drop L4.
            rows = model.export_sid(tokens[:, :3])
        elif adapter is not None and hasattr(adapter, "extend_anchor_collisions"):
            rows = adapter.extend_anchor_collisions(
                tokens[:, :3], adapter._phase1_full(), adapter._default_anchor(), sizes)
        else:
            rows = extend(tokens[:, :3], sizes) if extend else tokens[:, :3]
        backup = sid.parent / "item_sids.trainer.json"
        if not backup.is_file():
            backup.write_text(sid.read_text(encoding="utf-8"), encoding="utf-8")
        temporary = sid.with_suffix(".json.partial")
        temporary.write_text(json.dumps(_sid_payload(rows), indent=2), encoding="utf-8")
        temporary.replace(sid)
        rewritten = True
        if adapter is not None:
            _assert_frozen(adapter, rows)
        # The table now IS the checkpoint's export: it differs on no item. The
        # trainer's own table difference stays in ``original_differing_items``.
        same_l1, same_l3, differing = agreement(tokens, tokens[:, :3])
    manifest = {
        "schema": "genrec.stage2.export_manifest/1",
        "tree": str(Path(tree).relative_to(REPO)) if Path(tree).is_relative_to(REPO) else str(tree),
        "checkpoint": (str(Path(checkpoint).relative_to(REPO))
                       if Path(checkpoint).is_relative_to(REPO) else str(checkpoint)),
        "checkpoint_sha256": sha256_of(checkpoint),
        "sid": str(Path(sid).relative_to(REPO)) if Path(sid).is_relative_to(REPO) else str(sid),
        "sid_sha256": sha256_of(sid),
        "tokens_sha256": hashlib.sha256(tokens[:, :3].tobytes()).hexdigest(),
        "items": int(tokens.shape[0]),
        "same_l1": same_l1,
        "same_l3": same_l3,
        "differing_items": differing,
        "tokens_match": same_l3 > 0.9999,
        "rewritten_from_checkpoint": rewritten,
        "original_sid_sha256": original_sid_sha,
        "original_differing_items": original_differing,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if adapter is not None:
        if rewritten:
            manifest_path = Path(sid).parent / "STAGE2_MANIFEST.json"
            if not manifest_path.is_file():
                raise RuntimeError("v60 export adapter requires STAGE2_MANIFEST.json")
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            sources = tuple(Path(p) for p in old.get("source_files", {}))
            if not sources:
                raise RuntimeError("STAGE2_MANIFEST has no source_files to preserve")
            adapter.write_manifest(Path(sid).parent, Path(sid), source_files=sources)
        adapter.validate_manifest(Path(sid).parent, Path(sid))
    return manifest


def config_sizes(trainer) -> list[int]:
    """The codebook sizes the trainer's collision extension expects."""
    config = trainer._tokenizer_config()
    size = config.codebook_size
    return [int(size)] * int(config.codebook_num) if isinstance(size, int) else [int(s) for s in size]


def write_manifest(manifest: dict, path: Path) -> None:
    """Atomic: a half-written manifest must never be read as a verdict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sid", required=True)
    parser.add_argument("--tree", default="")
    parser.add_argument("--embeddings", default=str(EMBEDDINGS))
    parser.add_argument("--manifest", default="")
    parser.add_argument("--rewrite", action="store_true",
                        help="replace the SID with the checkpoint's table when they differ")
    parser.add_argument("--print-json", action="store_true")
    args = parser.parse_args()

    sid = Path(args.sid).resolve()
    if not sid.is_file():
        raise SystemExit(f"no SID at {sid}")
    arm = sid.parent.name
    tree = Path(args.tree).resolve() if args.tree else resolve_tree(arm)
    if tree is None:
        raise SystemExit(f"cannot find the Stage 2 source tree of {arm}")
    checkpoint = sid.parent / "rqvae_best.pth"
    if not checkpoint.is_file():
        raise SystemExit(f"no checkpoint beside {sid}")
    manifest = check(tree, checkpoint, sid, Path(args.embeddings), rewrite=args.rewrite)
    path = Path(args.manifest) if args.manifest else sid.parent / "export_manifest.json"
    write_manifest(manifest, path)
    if args.print_json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print("%s: tokens_match=%s (%d of %d items differ)%s -> %s" % (
            arm, manifest["tokens_match"], manifest["original_differing_items"],
            manifest["items"],
            " [rewritten from the checkpoint]" if manifest["rewritten_from_checkpoint"] else "",
            path))
    return 0 if manifest["tokens_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
