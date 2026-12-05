"""Issue #682: CoST writes its unique three codes unchanged and Stage3 reads them."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_cost3_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
RUN = "stage2_ad0a13ffff0342b48bde4955838d8950"
RESULT = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
SID = RESULT / "item_sids.json"
CHECKPOINT = RESULT / "rqvae_best.pth"
STAGE3_SNAPSHOT = "9956a50d6d8dc8f9af4ec979250c6e892f02f33e"
WORK = Path(__file__).resolve().parent / "tmp"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def old_extend(tokens: np.ndarray, codebook_sizes: list[int]) -> np.ndarray:
    """The pre-fix export path (issue #531), kept only as the measured old side."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for item_id, row in enumerate(tokens.tolist()):
        groups.setdefault(tuple(int(value) for value in row), []).append(item_id)
    offsets = np.cumsum([0, *codebook_sizes], dtype=np.int64)
    result = np.empty((len(tokens), tokens.shape[1] + 1), dtype=np.int64)
    for row, item_ids in groups.items():
        for occurrence, item_id in enumerate(item_ids):
            result[item_id, :-1] = np.asarray(row, dtype=np.int64)
            result[item_id, -1] = int(offsets[-1] + occurrence)
    return result


def load_frozen_stage3():
    work = REPO / "_issue682_frozen_stage3"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    archive = subprocess.check_output(
        ["git", "-C", str(REPO), "archive", STAGE3_SNAPSHOT, "stage3_T5Train"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(work)
    tree = work / "stage3_T5Train"
    sys.path.insert(0, str(tree))
    for name in list(sys.modules):
        if name == "model" or name.startswith("model.") or name == "data" or name.startswith("data."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location("frozen_stage3", tree / "train_HG-Rec.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return work, tree, module


def main() -> int:
    sys.path.insert(0, str(TREE))
    import train_rqvae as entry
    from model import RQVAE

    WORK.mkdir(parents=True, exist_ok=True)
    embeddings = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy")
    all_embeddings = torch.from_numpy(embeddings)
    config = entry._tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1], distance=entry.DISTANCE)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    all_embeddings = all_embeddings.to(device)
    item_ids = torch.arange(len(embeddings), dtype=torch.long, device=device)
    with torch.no_grad():
        greedy = model.get_indices(all_embeddings, item_ids=None).cpu().numpy().astype(np.int64)
        raw = model.get_indices(all_embeddings, item_ids=item_ids).cpu().numpy().astype(np.int64)
    codebook_sizes = list(config.codebook_size)
    new_rows = entry._sid_rows(raw, codebook_sizes)
    old_rows = old_extend(raw, codebook_sizes)
    conflicts = np.flatnonzero((greedy != raw).any(axis=1))
    conflict_example = None
    if len(conflicts):
        row = int(conflicts[0])
        conflict_example = {
            "item_id": row,
            "greedy": greedy[row].tolist(),
            "unique": raw[row].tolist(),
            "greedy_duplicate_count": int(
                (greedy == greedy[row]).all(axis=1).sum()),
        }

    new_json = WORK / "item_sids.json"
    new_npy = WORK / "sids_for_hgrec.npy"
    old_json = WORK / "old_item_sids.json"
    old_npy = WORK / "old_sids_for_hgrec.npy"
    new_json.write_text(json.dumps({str(i): [int(v) for v in row]
                                    for i, row in enumerate(new_rows)}))
    np.save(new_npy, new_rows)
    old_json.write_text(json.dumps({str(i): [int(v) for v in row]
                                    for i, row in enumerate(old_rows)}))
    np.save(old_npy, old_rows)

    stored = json.loads(SID.read_text())
    stored_rows = np.array([stored[str(i)] for i in range(len(stored))], dtype=np.int64)
    manifest = json.loads((RESULT / "export_manifest.json").read_text())
    stored_first3_equal = bool(np.array_equal(stored_rows[:, :3], raw))

    work, tree, frozen = load_frozen_stage3()
    try:
        ds_config = {
            "dataset_path": str(REPO / "results/stage0_build_parquet_2018"),
            "codebook_size": codebook_sizes,
            "max_len": 20,
            "pad_token_id": 0,
            "n_user_tokens": 1,
        }
        ds_new = frozen._build_dataset(ds_config, "train.parquet", "train", new_json)
        ds_old = frozen._build_dataset(ds_config, "train.parquet", "train", old_json)
        collate_new = frozen.make_sample_collator(ds_new)
        collate_old = frozen.make_sample_collator(ds_old)
        sample_new = collate_new(ds_new[0])
        sample_old = collate_old(ds_old[0])
        target_new = list(ds_new.data[0]["target"])
        reverse_ok = all(ds_new.code_to_item[tuple(code)] == item
                         for item, code in ds_new.item_to_code.items())
        labels_new = [int(v) for v in sample_new["labels"]]
        labels_old = [int(v) for v in sample_old["labels"]]
        frozen_sha = sha(tree / "train_HG-Rec.py")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    checks = {
        "export_width_is_three": {"value": int(new_rows.shape[1]), "ok": new_rows.shape[1] == 3},
        "export_equals_the_selected_codes": {
            "ok": bool(np.array_equal(new_rows, raw)),
            "mismatched_rows": int((new_rows != raw).any(axis=1).sum()),
        },
        "export_rows_are_unique": {
            "ok": len(np.unique(new_rows, axis=0)) == len(new_rows),
            "unique": int(len(np.unique(new_rows, axis=0))), "total": int(len(new_rows)),
        },
        "codes_inside_the_shared_table": {
            "ok": bool((new_rows >= 0).all() and (new_rows < codebook_sizes[0]).all()),
        },
        "old_export_appended_a_fourth_column": {
            "old_width": int(old_rows.shape[1]), "new_width": int(new_rows.shape[1]),
            "ok": old_rows.shape[1] == 4 and new_rows.shape[1] == 3,
        },
        "collision_rows_were_reselected_to_unique_codes": {
            "greedy_duplicate_groups": int(len(np.unique(greedy, axis=0))),
            "conflict_rows": int(len(conflicts)),
            "example": conflict_example,
            "ok": len(conflicts) > 0 and len(np.unique(raw, axis=0)) == len(raw),
        },
        "stage3_reads_three_codes": {
            "n_digit": int(ds_new.n_digit), "labels": labels_new,
            "target_codes_plus_one": [int(v) for v in target_new],
            "eos": int(ds_new.eos_token),
            "ok": ds_new.n_digit == 3 and len(labels_new) == 4
                  and labels_new[:3] == target_new and labels_new[3] == ds_new.eos_token,
        },
        "stage3_old_four_column_labels_were_four_plus_eos": {
            "n_digit": int(ds_old.n_digit), "label_length": len(labels_old),
            "ok": ds_old.n_digit == 4 and len(labels_old) == 5,
        },
        "three_codes_reverse_lookup_is_unique": {"ok": reverse_ok},
        "stored_export_first_three_match_the_quantiser": {"ok": stored_first3_equal},
        "checkpoint_matches_the_manifest": {
            "ok": manifest.get("checkpoint_sha256") == sha(CHECKPOINT),
            "checkpoint": str(CHECKPOINT),
        },
        "frozen_stage3_trainer": {
            "sha256": frozen_sha,
            "ok": frozen_sha == "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96",
        },
    }
    evidence = {
        "schema": "genrec.issue682.export/1",
        "arm": ARM,
        "candidate_commit": "8f668e64990d86a42dec09f2cd62ee5f60214853",
        "config_sha256": "df0b40f487b8f17813729f52429fe86f20f1846e81eee0e860f00d2539929295",
        "stage2_run": RUN,
        "sid_sha256": sha(SID),
        "checkpoint_sha256": sha(CHECKPOINT),
        "items": len(new_rows),
        "codebook_sizes": codebook_sizes,
        "new_sid_sha256": sha(new_json),
        "old_sid_sha256": sha(old_json),
        "checks": checks,
        "verdict": "PASS" if all(v.get("ok") for v in checks.values()) else "FAIL",
        "checked_at": str(np.datetime64("now")),
    }
    out = Path(__file__).resolve().parent / "export_evidence.json"
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"verdict": evidence["verdict"],
                      "checks": {k: v.get("ok") for k, v in checks.items()}},
                     indent=1))
    return 0 if evidence["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
