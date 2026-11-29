"""Issue #318 part B: which history positions the Stage3 decoder reads (position interventions)."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
STAGE3 = REPO / "stage3_T5Train"
DECODE = REPO / "results/research/issue139/decode_trace.py"
sys.path.insert(0, ".")
MODELS = {
    "behdcb": ("TIGER_2018_beh_rq", "stage2_dcb688995daf439fa1d4dbf6e7784253",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"),
    "brLH": ("TIGER_2018_brLH_rq", "stage2_64407d56c4ee4e8c9c79146e3bc62115",
             "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13"),
}
N_ITEMS = 9922
SEED = 42
BOOTSTRAP = 2000


def load_decode():
    spec = importlib.util.spec_from_file_location("decode_318", DECODE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["decode_318"] = module
    spec.loader.exec_module(module)
    return module


def load_trainer():
    spec = importlib.util.spec_from_file_location("genrec_stage3_318", STAGE3 / "train_HG-Rec.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["genrec_stage3_318"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    device = torch.device("cuda:0")
    decode = load_decode()
    trainer = load_trainer()
    from gpu_selection import build_code_tables, select_items
    examples = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                             columns=["user", "history", "seen_history", "target"]).to_pylist()
    users = np.array([row["user"] for row in examples])
    targets = np.array([row["target"] for row in examples])
    lengths = np.array([len(row["history"]) for row in examples])
    report = {"schema": "genrec.issue318.b/1", "rows": len(examples), "seed": SEED, "models": {}}
    rng = np.random.default_rng(SEED)
    for name, (arm, run_id, generation) in MODELS.items():
        gen = REPO / "results/stage3_T5Train" / generation
        final = json.loads((gen / "test_final.json").read_text())
        config = final["stage3_input_config"]
        config["dataset_path"] = str(REPO / "results/stage0_build_parquet_2018")
        ckpt = Path(final["best_checkpoint"])
        sid_path = Path(final["sid_path"])
        dataset = trainer.GenRecDataset(
            dataset_path=str(REPO / "results/stage0_build_parquet_2018/test.parquet"),
            code_path=str(sid_path), mode="evaluation",
            codebook_size=config["codebook_size"], max_len=config["max_len"],
            PAD_TOKEN=config["pad_token_id"], n_user_tokens=config["n_user_tokens"])
        config["vocab_size"] = dataset.vocab_size
        config["eos_token_id"] = dataset.eos_token
        model = trainer.HG_Rec(config).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        t5 = model.model
        collator = trainer.make_sample_collator(dataset, include_eval_metadata=True)
        loader = trainer.GenRecDataLoader(
            dataset, batch_size=512, shuffle=False, sample_collator=collator,
            max_token_seq_len=dataset.max_token_seq_len, include_seen=True,
            num_workers=0, pin_memory=True)
        from tools.issue252.final_evaluation import load_sid
        sids = load_sid(sid_path, N_ITEMS, (256, 256, 256))
        sid_l1 = np.array([row[0] for row in sids], dtype=np.int64)
        strata = defaultdict(list)
        for index, target in enumerate(targets):
            strata[(int(sid_l1[int(target)]), int(lengths[index]))].append(index)
        donor = np.arange(len(examples))
        for key, members in strata.items():
            members = np.array(members)
            if len(members) < 2:
                continue
            donor[members] = members[rng.permutation(len(members))]
        full_inputs, full_masks = [], []
        for batch in loader:
            full_inputs.append(batch["input_ids"])
            full_masks.append(batch["attention_mask"])
        full_inputs = torch.cat(full_inputs)
        full_masks = torch.cat(full_masks)
        donor_t = torch.from_numpy(donor).long()
        rows_t = torch.arange(len(examples))
        # interventions: the last history item's triplet and the first history item's triplet
        last_mask = torch.zeros_like(full_inputs, dtype=torch.bool)
        first_mask = torch.zeros_like(full_inputs, dtype=torch.bool)
        for index in range(len(examples)):
            length = int(lengths[index])
            last_stop = 1 + 3 * length
            last_mask[index, last_stop - 3:last_stop] = True
            first_mask[index, 1:4] = True
        last_swap = main_swap = None
        code_keys, code_items = build_code_tables(dataset.code_to_item, dataset.max_sid_token, device)
        n_items = int(max(dataset.item_to_code.keys())) + 1
        fallback = torch.tensor(list(dataset.fallback_item_ids), dtype=torch.long, device=device)
        ranks = {"real": [], "last_swap": [], "first_swap": []}
        traces = {"real": [], "last_swap": [], "first_swap": []}
        done = 0
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_tokens = batch["labels"][:, :dataset.n_digit]
            target_items = batch["target_item"].to(device)
            seen_items = batch["seen_item_ids"].to(device)
            seen_mask = batch["seen_mask"].to(device)
            size = int(input_ids.shape[0])
            sub_rows = rows_t[done:done + size]
            donor_rows = donor_t[done:done + size]
            last_ids = full_inputs.clone()
            last_ids[sub_rows[last_mask[sub_rows].any(dim=1)]] = full_inputs[donor_rows[last_mask[sub_rows].any(dim=1)]]
            first_ids = full_inputs.clone()
            first_ids[sub_rows[first_mask[sub_rows].any(dim=1)]] = full_inputs[donor_rows[first_mask[sub_rows].any(dim=1)]]
            # rebuild the per-position swap properly: copy only the masked positions
            last_ids = full_inputs.clone()
            fmask = last_mask[sub_rows]
            last_ids[sub_rows.unsqueeze(1).expand(-1, full_inputs.shape[1])[fmask]] = \
                full_inputs[donor_rows.unsqueeze(1).expand(-1, full_inputs.shape[1])[fmask]]
            first_ids = full_inputs.clone()
            gmask = first_mask[sub_rows]
            first_ids[sub_rows.unsqueeze(1).expand(-1, full_inputs.shape[1])[gmask]] = \
                full_inputs[donor_rows.unsqueeze(1).expand(-1, full_inputs.shape[1])[gmask]]
            views = {"real": input_ids,
                     "last_swap": last_ids[done:done + size].to(device),
                     "first_swap": first_ids[done:done + size].to(device)}
            for label, ids in views.items():
                mask = attention_mask if label == "real" else attention_mask
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_tokens, trace, in_final, final_rank = decode.traced_search(
                        t5, ids, mask, target_tokens, beam_size=20, n_digit=dataset.n_digit,
                        eos_token_id=t5.config.eos_token_id,
                        pad_token_id=t5.config.pad_token_id,
                        decoder_start_token_id=t5.config.decoder_start_token_id)
                traces[label].append({key: value for key, value in trace.items()})
                selected, _ = select_items(
                    out_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items, n_items, 10,
                    seen_items=seen_items, seen_mask=seen_mask, fallback=fallback,
                    max_token=dataset.max_sid_token)
                hit = selected.eq(target_items.unsqueeze(1)).any(dim=1)
                ranks[label].append(torch.where(hit, selected.eq(target_items.unsqueeze(1)).float()
                                                .argmax(dim=1), torch.full_like(target_items, -1)).cpu().numpy())
            done += size
        entry = {"arm": arm, "generation": generation, "sid_sha256": final["sid_sha256"],
                 "donor_changed": int((donor != np.arange(len(examples))).sum())}
        l2 = {label: np.concatenate([t["L2_survived"] for t in traces[label]]).astype(float)
              for label in traces}
        l1 = {label: np.concatenate([t["L1_survived"] for t in traces[label]]).astype(bool)
              for label in traces}
        rank = {label: np.concatenate(ranks[label]) for label in ranks}
        for label in traces:
            base = l1[label]
            entry[label] = {"l1_survived": float(base.mean()),
                            "l2_survived_given_l1": float(l2[label][base].mean()) if base.any() else None,
                            "r10": float((rank[label] >= 0).mean()),
                            "l2_rank_median": float(np.median(np.concatenate(
                                [t["L2_rank"] for t in traces[label]])[
                                np.concatenate([t["L2_rank"] for t in traces[label]]) >= 0]))}
        user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
        for label in ("last_swap", "first_swap"):
            mask = l1["real"] & l1[label]
            diff = l2["real"] - l2[label]
            rng2 = np.random.default_rng(SEED)
            draws = []
            for _ in range(BOOTSTRAP):
                drawn = rng2.choice(list(user_index), len(user_index), replace=True)
                idx = np.concatenate([user_index[u] for u in drawn])
                keep = idx[mask[idx]]
                draws.append(float(diff[keep].mean()) if len(keep) else 0.0)
            entry[f"paired_real_minus_{label}"] = {
                "rows_both_l1": int(mask.sum()),
                "diff": float(diff[mask].mean()) if mask.any() else None,
                "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]}
        report["models"][name] = entry
        del model, t5
        torch.cuda.empty_cache()
    (OUT / "ANALYSIS_318B.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
