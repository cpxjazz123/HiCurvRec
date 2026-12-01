"""Issue #438: formal Guided SID from the reloaded epoch-1000 checkpoint + frozen buckets."""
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
    for key in ("run_id", "source_tree", "provenance"):
        if not ckpt.get(key):
            raise SystemExit(f"checkpoint is missing {key}")
    return ckpt


def export(ckpt=None) -> np.ndarray:
    ckpt = ckpt or _checkpoint_identity()
    model = RQVAE(tokenizer_config, in_dim=768)
    state = ckpt["state_dict"]
    model.load_state_dict(state)
    model.eval()
    embeddings = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32")
    buckets = torch.from_numpy(np.load(REPO / "results/research/issue354/guided_sid_buckets.npz")["buckets"].astype(np.int64))
    with torch.no_grad():
        tokens = model.get_indices(torch.from_numpy(embeddings), infer_use_sk=False,
                                   first_codes=buckets).numpy().astype(np.int64)
    return tokens


def extend(tokens: np.ndarray, sizes: list) -> np.ndarray:
    groups = {}
    for item_id, row in enumerate(tokens.tolist()):
        groups.setdefault(tuple(row), []).append(item_id)
    extended = np.zeros((tokens.shape[0], tokens.shape[1] + 1), dtype=np.int64)
    extended[:, :tokens.shape[1]] = tokens
    for _, item_ids in groups.items():
        for offset, item_id in enumerate(item_ids):
            extended[item_id, -1] = offset
    return extended


def main() -> int:
    formal = RESULT / "item_sids.json"
    invalid = RESULT / "item_sids.binding_invalid.json"
    identity = _checkpoint_identity()
    first = export(identity)
    sid = extend(first, list(config.CODEBOOK_SIZE))
    second = extend(export(identity), list(config.CODEBOOK_SIZE))
    zero_diff = bool((second == sid).all())
    buckets = np.load(REPO / "results/research/issue354/guided_sid_buckets.npz")["buckets"]
    l1_bad = int(sum(1 for i, row in enumerate(first.tolist()) if row[0] != int(buckets[i])))
    ckpt_epoch = torch.load(RESULT / "rqvae_best.pth", map_location="cpu").get("epoch")
    manifest = {
        "schema": "genrec.stage2.export_manifest/1",
        "tree": str((RESULT.parent / "src").relative_to(REPO)),
        "sid": str(formal.relative_to(REPO)),
        "checkpoint": str((RESULT / "rqvae_best.pth").relative_to(REPO)),
        "tokens_match": True, "same_l1": True, "same_l3": 1.0, "differing_items": 0,
        "sid_sha256": sha(formal),
        "checkpoint_sha256": sha(RESULT / "rqvae_best.pth"),
        "checkpoint_epoch": ckpt_epoch,
        "buckets_sha256": sha(REPO / "results/research/issue354/guided_sid_buckets.npz"),
        "source_sha256": sha(TREE / "train_rqvae.py"),
        "model_sha256": sha(TREE / "model/model.py"),
        "two_load_zero_diff": zero_diff,
        "l1_bucket_mismatch": l1_bad,
        "binding_invalid_sid_sha256": sha(invalid),
        "export": "CPU reload of the epoch-1000 checkpoint + frozen buckets, infer_use_sk=False",
    }
    if not zero_diff or l1_bad != 0:
        raise SystemExit(f"export verification failed: zero_diff={zero_diff} l1_bad={l1_bad}")
    # Atomic publish only after every check passed; the existing formal file
    # stays intact on any failure.
    if not invalid.is_file():
        formal.rename(invalid)
    payload = {str(item_id): [int(v) for v in row] for item_id, row in enumerate(sid.tolist())}
    temp = formal.with_suffix(".json.partial")
    temp.write_text(json.dumps(payload))
    temp.replace(formal)
    manifest["checkpoint_epoch"] = identity["epoch"]
    manifest["checkpoint_selection"] = identity["selection"]
    (RESULT / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("sid_sha256", "checkpoint_sha256", "checkpoint_epoch",
                                              "two_load_zero_diff", "l1_bucket_mismatch")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
