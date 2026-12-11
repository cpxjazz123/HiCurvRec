"""Issue #438/#439/#440: formal Guided SID from the reloaded epoch-1000 checkpoint.

The export is a consistent, recoverable publish:
1. one verified checkpoint identity (epoch 1000, selection final_epoch, the run's
   actual source/config/bucket hashes compared by value);
2. two independent reloads must agree on the full SID and the L1 bucket;
3. the new payload's exact bytes define sid_sha256;
4. a temp SID + a temp manifest are written first; the old SID is backed up only
   when a backup does not exist yet, and the formal SID/manifest are replaced only
   after every check passed.  On a failure at any stage the previous valid combo
   survives; downstream consumes a combo only when the manifest hash matches the
   SID bytes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_guided_rq"
RUN = "stage2_bc22f15a99c84201843ddd69e9bbced1"
RESULT = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
TREE = REPO / "stage2_RQ-VAE" / ARM
SPEC = REPO / "results/research/issue354/guided_sid_buckets.npz"
EMBEDDINGS = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
EXPECTED_EMBEDDINGS_SHA256 = "9203455102bb827891dd201add6c4fc6e479beadae4e9e055e6060befbf90a4b"
EXPECTED_BUCKETS_SHA256 = "14d677c59cdc65c59546a757411daa192abf78a8f52c744cac54921368c98f82"
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from train_config import load_train_config  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
config = load_train_config(TREE / "config/train_config.json")
tokenizer_config = type("C", (), {
    "hidden_sizes": config.HIDDEN_SIZES, "codebook_dim": config.CODEBOOK_DIM,
    "codebook_num": config.CODEBOOK_NUM, "codebook_size": config.CODEBOOK_SIZE,
    "vq_type": config.VQ_TYPE, "beta": config.BETA, "sk_epsilon": config.SK_EPSILON,
    "sk_iters": config.SK_ITERS, "dropout": 0.0,
    "ema_decay": getattr(config, "EMA_DECAY", 0.99), "fix_code_embs": False})()


def _checkpoint_identity():
    ckpt = torch.load(RESULT / "rqvae_best.pth", map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise SystemExit("checkpoint is not a run wrapper")
    if ckpt.get("epoch") != 1000:
        raise SystemExit(f"checkpoint epoch is {ckpt.get('epoch')!r}, not 1000")
    if ckpt.get("selection") != "final_epoch":
        raise SystemExit(f"checkpoint selection is {ckpt.get('selection')!r}, not final_epoch")
    provenance = ckpt.get("provenance") or {}
    source = ckpt.get("source_tree")
    if ckpt.get("run_id") != RUN:
        raise SystemExit(f"checkpoint run_id {ckpt.get('run_id')!r} is not the registered run")
    if not source:
        raise SystemExit("checkpoint is missing the source identity")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.stage2_runtime.archive_audit import source_hashes
    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = REPO / source_path
    if provenance.get("candidate_sources") != source_hashes(source_path):
        raise SystemExit("checkpoint candidate source hashes do not match the tree")
    config_sha = sha(TREE / "config/train_config.json")
    candidates = provenance.get("candidate_sources", {})
    if candidates.get("config/train_config.json") != config_sha:
        raise SystemExit("checkpoint config hash does not match the frozen config")
    for relative in ("train_rqvae.py", "model/model.py", "model/layers.py"):
        if candidates.get(relative) != sha(TREE / relative):
            raise SystemExit(f"checkpoint provenance does not match the imported {relative}")
    if sha(EMBEDDINGS) != EXPECTED_EMBEDDINGS_SHA256:
        raise SystemExit("input embeddings differ from the frozen training input")
    return ckpt


def export(ckpt, buckets) -> np.ndarray:
    model = RQVAE(tokenizer_config, in_dim=768)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    embeddings = np.load(EMBEDDINGS).astype("float32")
    with torch.no_grad():
        return model.get_indices(torch.from_numpy(embeddings), infer_use_sk=False,
                                 first_codes=buckets).numpy().astype(np.int64)


def extend(tokens: np.ndarray) -> np.ndarray:
    groups = {}
    for item_id, row in enumerate(tokens.tolist()):
        groups.setdefault(tuple(row), []).append(item_id)
    extended = np.zeros((tokens.shape[0], tokens.shape[1] + 1), dtype=np.int64)
    extended[:, :tokens.shape[1]] = tokens
    for _, item_ids in groups.items():
        for offset, item_id in enumerate(item_ids):
            extended[item_id, -1] = offset
    return extended


def _publish(formal_sid: Path, manifest_path: Path, sid_bytes: bytes, manifest: dict,
             backup: Path) -> None:
    old_sid = formal_sid.read_bytes() if formal_sid.is_file() else None
    if old_sid is not None and not backup.is_file():
        backup.write_bytes(old_sid)
    temp_sid = formal_sid.with_suffix(".json.partial")
    temp_manifest = manifest_path.with_suffix(".json.partial")
    temp_sid.write_bytes(sid_bytes)
    temp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    try:
        temp_sid.replace(formal_sid)
        temp_manifest.replace(manifest_path)
    except Exception:
        if old_sid is not None:
            formal_sid.write_bytes(old_sid)
        raise


def main() -> int:
    formal = RESULT / "item_sids.json"
    manifest_path = RESULT / "export_manifest.json"
    backup = RESULT / "item_sids.binding_invalid.json"
    identity = _checkpoint_identity()
    if sha(SPEC) != EXPECTED_BUCKETS_SHA256:
        raise SystemExit("bucket map hash differs from the frozen mapping")
    buckets_np = np.load(SPEC)["buckets"].astype(np.int64)
    buckets = torch.from_numpy(buckets_np)
    first = extend(export(identity, buckets))
    second = extend(export(identity, buckets))
    l1_bad = int(sum(1 for i, row in enumerate(first.tolist()) if row[0] != int(buckets_np[i])))
    if not (second == first).all() or l1_bad:
        raise SystemExit(f"export verification failed: zero_diff={(second == first).all()} l1_bad={l1_bad}")
    payload = {str(item_id): [int(v) for v in row] for item_id, row in enumerate(first.tolist())}
    sid_bytes = json.dumps(payload).encode("utf-8")
    manifest = {
        "schema": "genrec.stage2.export_manifest/1",
        "tree": str((RESULT.parent / "src").relative_to(REPO)),
        "sid": str(formal.relative_to(REPO)),
        "checkpoint": str((RESULT / "rqvae_best.pth").relative_to(REPO)),
        "tokens_match": True, "same_l1": True, "same_l3": 1.0, "differing_items": 0,
        "sid_sha256": hashlib.sha256(sid_bytes).hexdigest(),
        "checkpoint_sha256": sha(RESULT / "rqvae_best.pth"),
        "checkpoint_epoch": identity["epoch"],
        "checkpoint_selection": identity["selection"],
        "run_id": identity["run_id"],
        "buckets_sha256": sha(SPEC),
        "source_sha256": sha(TREE / "train_rqvae.py"),
        "model_sha256": sha(TREE / "model/model.py"),
        "embeddings_sha256": sha(EMBEDDINGS),
        "two_load_zero_diff": True,
        "l1_bucket_mismatch": 0,
    }
    _publish(formal, manifest_path, sid_bytes, manifest, backup)
    # Downstream contract: the published pair must be hash-consistent.
    assert sha(formal) == manifest["sid_sha256"]
    print(json.dumps({"sid_sha256": manifest["sid_sha256"], "checkpoint_sha256": manifest["checkpoint_sha256"],
                      "checkpoint_epoch": identity["epoch"], "two_load_zero_diff": True,
                      "l1_bucket_mismatch": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
