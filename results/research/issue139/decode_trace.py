"""Decode-history producer for the 6-piece archive (CLAUDE.md 6b).

Replays one finished Stage3 generation read-only (checkpoint never modified), records the
per-sample decode history, and writes ``decode_trace.npz`` plus its compact
``decode_trace_table.csv`` next to its ``test_final.json``. The
replay must reproduce the archived per-sample target_rank exactly (0 mismatches) or the trace is
refused: the archive may only carry a decode history that is the measured one.

    python3 results/research/issue139/decode_trace.py TIGER_2018_brLH_rq \
        --generation Amazon_2018_Instruments/Nov-30-2026_01-38-13
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STAGE3_DIR = REPO / "stage3_T5Train"
sys.path.insert(0, str(STAGE3_DIR))
BATCH = 512
DERIVED_TABLE = "decode_trace_table.csv"
DERIVED_META = "decode_trace_table.meta.json"
SCORE_SCALE = 1000
DERIVED_COLUMNS = (
    "global_row", "hit", "item_rank", "L1_rank", "L2_rank", "L3_rank",
    "L1_survived", "L2_survived", "L3_survived",
    "sid_in_final", "sid_final_rank",
)
COMPETITION_COLUMNS = (
    "L1_gap", "L2_gap", "L3_gap",
    "L1_sib", "L2_sib", "L3_sib",
    "target_L1_code", "target_L2_code", "target_L3_code",
    "L1_beam", "L2_beam", "L3_beam",
)
SCORE_CONVENTION = "L*_gap = L*_cut - L*_parent_score/step - L*_token_lp/step; all score fields are fixed-point x1000"


def normalized_gap(parent_score, token_lp, cut, step):
    """Competition gap in the step-normalised score convention."""
    return cut - parent_score / float(step) - token_lp / float(step)


def sibling_count(slot_beams, fill, best):
    """Retained entries whose parent prefix equals the correct parent."""
    return ((slot_beams == best.unsqueeze(1)) & fill).sum(dim=1)


def load_sid_mapping(path: Path | str | None) -> dict:
    if path is None:
        return {}
    return json.loads(Path(path).read_text())


def _target_codes(target_item: int, item_sids: dict) -> tuple[int, int, int]:
    row = item_sids.get(str(int(target_item)))
    if row is None or len(row) < 3:
        return (-1, -1, -1)
    return (int(row[0]), int(row[1]), int(row[2]))


def write_derived_table(output: Path, arrays: dict, identity: dict,
                        item_sids: dict | None = None) -> Path:
    """Write the compact per-row table and its self-describing sidecar.

    Vectorised: every numeric column is assembled as one int64 matrix and emitted
    with ``csv.writerows``; there is no per-cell Python loop over the rows.  The
    raw trace is the one captured by the in-test beam search (no replay).
    """
    missing = [key for key in (*DERIVED_COLUMNS, "identity_json") if key not in arrays]
    if missing:
        raise ValueError("decode trace lacks derived-table arrays: " + ", ".join(missing))
    if item_sids is None:
        sid_path = identity.get("sid_path")
        item_sids = load_sid_mapping(sid_path) if sid_path else {}
    extended = all(key in arrays for key in COMPETITION_COLUMNS
                   if not key.startswith("target_")) and bool(item_sids)
    columns = (*DERIVED_COLUMNS, *(COMPETITION_COLUMNS if extended else ()))
    rows = len(arrays["global_row"])
    base = np.column_stack([np.asarray(arrays[column], dtype=np.int64)
                            for column in DERIVED_COLUMNS])
    if extended:
        gaps = np.column_stack([np.asarray(arrays[f"L{step}_gap"], dtype=np.int64)
                                for step in (1, 2, 3)])
        sibs = np.column_stack([np.asarray(arrays[f"L{step}_sib"], dtype=np.int64)
                                for step in (1, 2, 3)])
        beams = np.column_stack([np.asarray(arrays[f"L{step}_beam"], dtype=np.int64)
                                 for step in (1, 2, 3)])
        target_items = np.asarray(arrays["target_item"], dtype=np.int64)
        target_codes = np.full((rows, 3), -1, dtype=np.int64)
        known = []
        for key, value in (item_sids or {}).items():
            try:
                item = int(key)
            except (TypeError, ValueError):
                continue
            if len(value) >= 3:
                known.append((item, value))
        if known:
            max_item = int(target_items.max()) if target_items.size else -1
            width = max(max(item for item, _ in known), max_item) + 1
            lookup = np.full((width, 3), -1, dtype=np.int64)
            for item, value in known:
                if 0 <= item < width:
                    lookup[item] = (int(value[0]), int(value[1]), int(value[2]))
            valid = (target_items >= 0) & (target_items < width)
            target_codes[valid] = lookup[target_items[valid]]
        matrix = np.column_stack([base, gaps, sibs, target_codes, beams])
    else:
        matrix = base
    destination = Path(output).with_name(DERIVED_TABLE)
    checkpoint_sha = str(identity.get("checkpoint_sha256", ""))
    sid_sha = str(identity.get("sid_sha256", ""))
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow((*columns, "checkpoint_sha256", "sid_sha256"))
        writer.writerows((*row, checkpoint_sha, sid_sha) for row in matrix.tolist())
    meta = {
        "schema": "genrec.decode_trace_table/1",
        "columns": [*columns, "checkpoint_sha256", "sid_sha256"],
        "rows": int(rows),
        "npz_sha256": sha(Path(output)),
        "checkpoint_sha256": str(identity.get("checkpoint_sha256", "")),
        "sid_sha256": str(identity.get("sid_sha256", "")),
        "score_scale": SCORE_SCALE,
        "score_convention": SCORE_CONVENTION,
        "has_competition_fields": bool(extended),
        "source_npz": str(Path(output)),
    }
    destination.with_name(DERIVED_META).write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


def ensure_derived_table(trace_path: Path) -> Path:
    """Generate the derived CSV from an existing decode_trace.npz if necessary."""
    trace_path = Path(trace_path)
    with np.load(trace_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    identity = json.loads(str(arrays["identity_json"]))
    return write_derived_table(trace_path, arrays, identity)


def read_derived_table(path: Path | str) -> tuple[list[dict], dict]:
    """Read a derived table; absent legacy columns are None, never zero."""
    path = Path(path)
    numeric = set(DERIVED_COLUMNS) | set(COMPETITION_COLUMNS)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = []
        for row in reader:
            rows.append({key: (int(value) if key in numeric and value not in ("", None) else
                               None if key in numeric else value)
                         for key, value in row.items()})
    meta_path = path.with_name(DERIVED_META)
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if meta:
        if meta.get("columns") != columns:
            raise ValueError("derived-table meta columns disagree with the CSV header")
        if int(meta.get("rows", -1)) != len(rows):
            raise ValueError("derived-table meta rows disagree with the CSV")
    for row in rows:
        for column in COMPETITION_COLUMNS:
            row.setdefault(column, None)
    return rows, meta


def trace_batch_size(config):
    """Use the generation's own infer batch so the replay matches the test path."""
    return int(config.get("infer_size") or BATCH)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_archived_predictions(generation: Path) -> list[dict]:
    """The archived per-sample predictions, merged across the DDP per-rank shards.

    A single-GPU run writes one predictions/rank0.jsonl; a 4-rank DDP run writes rank0..rank3.jsonl
    covering the test set between them. The replay rows come in the dataset's global-row order, so
    the merged list is sorted by global_row.
    """
    paths = sorted((Path(generation) / "predictions").glob("rank*.jsonl"))
    rows = []
    for path in paths:
        with path.open() as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    if not rows:
        raise SystemExit("no archived predictions under %s/predictions" % generation)
    rows.sort(key=lambda row: int(row["global_row"]))
    return rows


def load_trainer(module_name="genrec_stage3_trace"):
    spec = importlib.util.spec_from_file_location(module_name, STAGE3_DIR / "train_HG-Rec.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def traced_search(t5, input_ids, attention_mask, target_tokens, *, beam_size, n_digit,
                  eos_token_id, pad_token_id, decoder_start_token_id, force_first=False):
    """sid_beam_search with per-step tracing of the true prefix; returns tokens + arrays."""
    batch = int(input_ids.shape[0])
    beam = int(beam_size)
    vocab = int(t5.config.vocab_size)
    max_len = 1 + int(n_digit) + 1
    device = input_ids.device
    rows = batch * beam
    neg = torch.finfo(torch.float32).min
    target = target_tokens.to(device).long()
    target_rows = target.repeat_interleave(beam, dim=0)

    encoder_hidden = t5.get_encoder()(input_ids=input_ids, attention_mask=attention_mask
                                      ).last_hidden_state.repeat_interleave(beam, dim=0)
    enc_mask = attention_mask.repeat_interleave(beam, dim=0)
    beam_scores = torch.full((batch, beam), -1e9, device=device)
    beam_scores[:, 0] = 0.0
    beam_scores = beam_scores.reshape(-1)
    generated = torch.full((rows, max_len), pad_token_id, dtype=torch.long, device=device)
    generated[:, 0] = decoder_start_token_id

    trace = {key: np.full(batch, -1, dtype=np.int64) for key in
             ("L1_rank", "L2_rank", "L3_rank", "L1_beam", "L2_beam", "L3_beam",
              "L1_survived", "L2_survived", "L3_survived",
              "L1_parent_score", "L2_parent_score", "L3_parent_score",
              "L1_token_lp", "L2_token_lp", "L3_token_lp",
              "L1_cut", "L2_cut", "L3_cut",
              "L1_sib", "L2_sib", "L3_sib",
              "L1_gap", "L2_gap", "L3_gap")}
    hyp_scores = torch.full((batch, beam), neg, device=device)
    hyp_tokens = torch.full((batch, beam, max_len), pad_token_id, dtype=torch.long, device=device)
    hyp_len = torch.zeros((batch, beam), dtype=torch.long, device=device)
    ranks = torch.arange(2 * beam, device=device).unsqueeze(0)
    example_rows = torch.arange(batch, device=device).unsqueeze(-1) * beam

    past_key_values = None
    cur_len = 1
    while cur_len < max_len:
        decoder_out = t5.decoder(
            input_ids=generated[:, cur_len - 1:cur_len],
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=enc_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = decoder_out.past_key_values
        hidden = decoder_out.last_hidden_state[:, -1]
        if getattr(t5.config, "tie_word_embeddings", True):
            hidden = hidden * (t5.config.d_model ** -0.5)
        logprobs = torch.log_softmax(t5.lm_head(hidden).float(), dim=-1)

        if cur_len <= 3:
            step = cur_len
            prefix_ok = (generated[:, 1:cur_len] == target_rows[:, :cur_len - 1]).all(dim=1)
            prefix_ok = prefix_ok.view(batch, beam)
            scores_view = beam_scores.view(batch, beam)
            best = torch.where(prefix_ok, scores_view,
                               torch.full_like(scores_view, neg)).argmax(dim=1)
            has = prefix_ok.any(dim=1)
            token = target[:, step - 1]
            lp = logprobs.view(batch, beam, vocab)
            chosen = lp[torch.arange(batch, device=device), best, token]
            rank = (lp[torch.arange(batch, device=device), best] > chosen.unsqueeze(1)).sum(dim=1)
            rank = torch.where(has, rank, torch.full_like(rank, -1))
            trace[f"L{step}_rank"] = rank.cpu().numpy()
            trace[f"L{step}_beam"] = torch.where(has, best, torch.full_like(best, -1)).cpu().numpy()
            parent_score = scores_view[torch.arange(batch, device=device), best]
            trace[f"L{step}_parent_score"] = torch.where(
                has, torch.round(parent_score * SCORE_SCALE).long(),
                torch.full_like(parent_score, -1, dtype=torch.long)).cpu().numpy()
            trace[f"L{step}_token_lp"] = torch.where(
                has, torch.round(chosen * SCORE_SCALE).long(),
                torch.full_like(chosen, -1, dtype=torch.long)).cpu().numpy()

        if force_first and cur_len == 1:
            token = target[:, 0]
            score = logprobs.view(batch, beam, vocab)[:, 0, :].gather(
                1, token.unsqueeze(1)).squeeze(1)
            beam_scores = torch.full((rows,), neg, device=device)
            beam_scores[example_rows.reshape(-1)] = score
            generated = torch.full((rows, max_len), pad_token_id, dtype=torch.long, device=device)
            generated[:, 0] = decoder_start_token_id
            generated[:, 1] = token.repeat_interleave(beam)
            cur_len += 1
            continue

        cand = (logprobs + beam_scores.unsqueeze(-1)).view(batch, beam * vocab)
        _sorted, _idx = torch.sort(cand, dim=-1, descending=True, stable=True)
        top_scores, top_tokens = _sorted[:, :2 * beam], _idx[:, :2 * beam]
        top_beams = torch.div(top_tokens, vocab, rounding_mode="floor")
        top_tokens = top_tokens % vocab

        take_eos = (top_tokens == eos_token_id) & (ranks < beam)
        src_rows = (example_rows + top_beams).reshape(-1)
        new_tokens = generated.index_select(0, src_rows).view(batch, 2 * beam, max_len)
        new_scores = (top_scores / cur_len).masked_fill(~take_eos, neg)
        union_scores = torch.cat([hyp_scores, new_scores], dim=1)
        _sorted, _idx = torch.sort(union_scores, dim=1, descending=True, stable=True)
        best_scores, best_idx = _sorted[:, :beam], _idx[:, :beam]
        union_tokens = torch.cat([hyp_tokens, new_tokens], dim=1)
        union_len = torch.cat(
            [hyp_len, torch.where(take_eos, torch.full_like(top_tokens, cur_len),
                                  torch.zeros_like(top_tokens))], dim=1)
        hyp_tokens = torch.gather(union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
        hyp_len = torch.gather(union_len, 1, best_idx)
        hyp_scores = best_scores

        keep = ~(top_tokens == eos_token_id)
        slot = torch.cumsum(keep.long(), dim=1) - 1
        fill = keep & (slot < beam)
        bidx = torch.arange(batch, device=device).unsqueeze(1).expand_as(top_scores)
        slot_scores = torch.zeros((batch, beam), device=device)
        slot_tokens = torch.zeros((batch, beam), dtype=torch.long, device=device)
        slot_beams = torch.zeros((batch, beam), dtype=torch.long, device=device)
        slot_scores[bidx[fill], slot[fill]] = top_scores[fill]
        slot_tokens[bidx[fill], slot[fill]] = top_tokens[fill]
        slot_beams[bidx[fill], slot[fill]] = top_beams[fill]
        slot_fill = torch.zeros_like(slot_beams, dtype=torch.bool)
        slot_fill[bidx[fill], slot[fill]] = True

        src = (example_rows + slot_beams).reshape(-1)
        generated = generated.index_select(0, src)
        generated[:, cur_len] = slot_tokens.reshape(-1)
        beam_scores = slot_scores.reshape(-1)
        past_key_values = tuple(tuple(t.index_select(0, src) for t in layer)
                                for layer in past_key_values)
        if cur_len <= 3:
            cut = slot_scores[:, -1] / cur_len
            sib = sibling_count(slot_beams, slot_fill, best)
            gap = normalized_gap(parent_score, chosen, cut, cur_len)
            trace[f"L{cur_len}_cut"] = torch.where(
                has, torch.round(cut * SCORE_SCALE).long(),
                torch.full_like(cut, -1, dtype=torch.long)).cpu().numpy()
            trace[f"L{cur_len}_sib"] = torch.where(
                has, sib.long(), torch.full_like(sib, -1, dtype=torch.long)).cpu().numpy()
            trace[f"L{cur_len}_gap"] = torch.where(
                has, torch.round(gap * SCORE_SCALE).long(),
                torch.full_like(gap, -1, dtype=torch.long)).cpu().numpy()
        cur_len += 1

        if cur_len <= 4:
            step = cur_len - 1
            if step <= 3:
                survived = ((generated[:, 1:step + 1] == target_rows[:, :step]).all(dim=1)
                            .view(batch, beam).any(dim=1))
                trace[f"L{step}_survived"] = survived.cpu().numpy()

    final_scores = beam_scores.view(batch, beam) / max_len
    union_scores = torch.cat([hyp_scores, final_scores], dim=1)
    _sorted, _idx = torch.sort(union_scores, dim=1, descending=True, stable=True)
    best_scores, best_idx = _sorted[:, :beam], _idx[:, :beam]
    union_tokens = torch.cat([hyp_tokens, generated.view(batch, beam, max_len)], dim=1)
    union_len = torch.cat(
        [hyp_len, torch.full((batch, beam), max_len, dtype=torch.long, device=device)], dim=1)
    out_tokens = torch.gather(union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
    out_len = torch.gather(union_len, 1, best_idx)
    ar = torch.arange(batch, device=device).unsqueeze(1).expand(-1, beam)
    sl = torch.arange(beam, device=device).unsqueeze(0).expand(batch, -1)
    add_eos = out_len < max_len
    out_tokens[ar[add_eos], sl[add_eos], out_len[add_eos]] = eos_token_id
    matches = (out_tokens[:, :, 1:1 + n_digit] == target.unsqueeze(1)).all(dim=-1)
    in_final = matches.any(dim=1)
    final_rank = torch.where(in_final, matches.float().argmax(dim=1),
                             torch.full((batch,), -1, dtype=torch.long, device=device))
    return out_tokens, trace, in_final.cpu().numpy(), final_rank.cpu().numpy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--generation", default="",
                        help="Stage3 generation (run directory or test_final.json path)")
    args = parser.parse_args()
    stage3_root = REPO / "results/stage3_T5Train" / args.arm
    if args.generation:
        generation = None
        for candidate in (Path(args.generation), stage3_root / args.generation,
                          stage3_root / "logs" / args.generation):
            if (candidate / "test_final.json").is_file():
                generation = candidate.resolve()
                break
        if generation is None:
            raise SystemExit("generation not found under %s" % stage3_root)
    else:
        found = sorted(stage3_root.glob("logs/*/*/test_final.json"))
        if len(found) != 1:
            raise SystemExit("generation is ambiguous or missing; pass --generation")
        generation = found[0].parent
    generation = generation.resolve()
    if not generation.is_relative_to((REPO / "results/stage3_T5Train").resolve()):
        raise SystemExit("generation outside results/stage3_T5Train")
    final = json.loads((generation / "test_final.json").read_text())
    config = final["stage3_input_config"]
    checkpoint = Path(final["best_checkpoint"]).resolve()
    sid = Path(final["sid_path"]).resolve()
    if not checkpoint.is_file():
        raise SystemExit("missing Stage3 checkpoint: %s" % checkpoint)
    if sha(sid) != final["sid_sha256"]:
        raise SystemExit("SID sha256 mismatch")
    archived = load_archived_predictions(generation)
    archived_rank = np.array([row["target_rank"] if row["target_rank"] is not None else -1
                              for row in archived], dtype=np.int64)
    archived_global = np.array([int(row["global_row"]) for row in archived], dtype=np.int64)

    device = torch.device("cuda:0")
    trainer = load_trainer()
    dataset = trainer.GenRecDataset(
        dataset_path=str(REPO / "results/stage0_build_parquet_2018/test.parquet"),
        code_path=str(sid), mode="evaluation",
        codebook_size=config["codebook_size"], max_len=config["max_len"],
        PAD_TOKEN=config["pad_token_id"], n_user_tokens=config["n_user_tokens"])
    config["dataset_path"] = str(REPO / "results/stage0_build_parquet_2018")
    config["vocab_size"] = dataset.vocab_size
    config["eos_token_id"] = dataset.eos_token
    model = trainer.HG_Rec(config).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    t5 = model.model
    collator = trainer.make_sample_collator(dataset, include_eval_metadata=True)
    loader = trainer.GenRecDataLoader(
        dataset, batch_size=trace_batch_size(config), shuffle=False,
        sample_collator=collator, max_token_seq_len=dataset.max_token_seq_len,
        include_seen=True, num_workers=0, pin_memory=True)
    from gpu_selection import build_code_tables, select_items
    code_keys, code_items = build_code_tables(dataset.code_to_item, dataset.max_sid_token, device)
    n_items = int(max(dataset.item_to_code.keys())) + 1
    fallback = torch.tensor(list(dataset.fallback_item_ids), dtype=torch.long, device=device)
    collected = {key: [] for key in ("L1_rank", "L2_rank", "L3_rank", "L1_beam", "L2_beam",
                                     "L3_beam", "L1_survived", "L2_survived", "L3_survived",
                                     "L1_parent_score", "L2_parent_score", "L3_parent_score",
                                     "L1_token_lp", "L2_token_lp", "L3_token_lp",
                                     "L1_cut", "L2_cut", "L3_cut",
                                     "L1_sib", "L2_sib", "L3_sib",
                                     "L1_gap", "L2_gap", "L3_gap")}
    arrays = {key: [] for key in ("global_row", "target_item", "target_sid", "hit", "item_rank",
                                  "sid_in_final", "sid_final_rank", "forced_hit")}
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        target_tokens = batch["labels"][:, :dataset.n_digit]
        target_items = batch["target_item"].to(device)
        seen_items = batch["seen_item_ids"].to(device)
        seen_mask = batch["seen_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_tokens, trace, in_final, final_rank = traced_search(
                t5, input_ids, attention_mask, target_tokens,
                beam_size=20, n_digit=dataset.n_digit,
                eos_token_id=t5.config.eos_token_id,
                pad_token_id=t5.config.pad_token_id,
                decoder_start_token_id=t5.config.decoder_start_token_id)
            forced_tokens, _, _, _ = traced_search(
                t5, input_ids, attention_mask, target_tokens,
                beam_size=20, n_digit=dataset.n_digit,
                eos_token_id=t5.config.eos_token_id,
                pad_token_id=t5.config.pad_token_id,
                decoder_start_token_id=t5.config.decoder_start_token_id, force_first=True)
        selected, from_fallback = select_items(
            out_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items, n_items, 10,
            seen_items=seen_items, seen_mask=seen_mask, fallback=fallback,
            max_token=dataset.max_sid_token)
        hit = selected.eq(target_items.unsqueeze(1))
        hit_any = hit.any(dim=1)
        rank = torch.where(hit_any, hit.float().argmax(dim=1),
                           torch.full_like(target_items, -1))
        forced, _ = select_items(
            forced_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items, n_items, 10,
            seen_items=seen_items, seen_mask=seen_mask, fallback=fallback,
            max_token=dataset.max_sid_token)
        forced_hit = forced.eq(target_items.unsqueeze(1)).any(dim=1)
        arrays["global_row"].append(batch["global_row"].numpy()
                                    if "global_row" in batch else
                                    np.arange(len(hit_any)) + len(np.concatenate(arrays["hit"]))
                                    if arrays["hit"] else np.arange(len(hit_any)))
        arrays["target_item"].append(target_items.cpu().numpy())
        arrays["target_sid"].append(target_tokens.detach().cpu().numpy().astype(np.int64))
        arrays["hit"].append(hit_any.cpu().numpy())
        arrays["item_rank"].append(rank.cpu().numpy())
        arrays["sid_in_final"].append(in_final)
        arrays["sid_final_rank"].append(final_rank)
        arrays["forced_hit"].append(forced_hit.cpu().numpy())
        for key in collected:
            collected[key].append(trace[key])
    order = np.argsort(np.concatenate(arrays["global_row"]).astype(np.int64), kind="stable")
    npz = {key: np.concatenate(values)[order]
           for key, values in {**collected, **arrays}.items()}
    npz["target_item"] = npz["target_item"].astype(np.int64)
    npz["target_sid"] = npz["target_sid"].astype(np.int64)
    npz["hit"] = npz["hit"].astype(np.int64)
    npz["item_rank"] = npz["item_rank"].astype(np.int64)
    npz["sid_in_final"] = npz["sid_in_final"].astype(np.int64)
    npz["sid_final_rank"] = npz["sid_final_rank"].astype(np.int64)
    npz["forced_hit"] = npz["forced_hit"].astype(np.int64)
    if not np.array_equal(npz["global_row"].astype(np.int64), archived_global):
        raise SystemExit("replay rows do not align with the archived predictions "
                         "(%d replay vs %d archived)" % (len(npz["global_row"]), len(archived_global)))
    rank_diff = int((npz["item_rank"] != archived_rank).sum())
    if rank_diff:
        raise SystemExit("replay does not reproduce the archived ranks (%d mismatches); "
                         "refusing to write a decode trace" % rank_diff)
    stage = np.full(len(npz["hit"]), -1, dtype=np.int64)
    alive = np.ones(len(stage), dtype=bool)
    for index in range(1, 4):
        lost = alive & ~npz[f"L{index}_survived"].astype(bool)
        stage[lost] = index - 1
        alive &= ~lost
    lost_final = alive & ~npz["sid_in_final"].astype(bool)
    stage[lost_final] = 3
    stage_names = ("step1", "step2", "step3", "final20")
    summary = {
        "rows": int(len(npz["hit"])),
        "r10": float(npz["hit"].mean()),
        "forced_first_hit_rate": float(npz["forced_hit"].mean()),
        "sid_in_final_rate": float(npz["sid_in_final"].mean()),
        "stage_counts": {stage_names[i]: int((stage == i).sum()) for i in range(4)},
        "stage_share": {stage_names[i]: float((stage == i).mean()) for i in range(4)},
        "survived_all": float((stage == -1).mean()),
        "L1_rank_median": float(np.median(npz["L1_rank"])),
        "rank_mismatches": rank_diff,
    }
    identity = {
        "schema": "genrec.decode_trace/1",
        "arm": args.arm,
        "generation": str(generation.relative_to(REPO)),
        "sid_sha256": final["sid_sha256"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "beam_size": 20,
        "infer_batch": BATCH,
        "rows": summary["rows"],
        "r10": summary["r10"],
        "rank_mismatches": rank_diff,
        "sid_path": str(sid),
    }
    npz["identity_json"] = np.array(json.dumps(identity, sort_keys=True))
    npz["summary_json"] = np.array(json.dumps(summary, sort_keys=True))
    output = generation / "decode_trace.npz"
    np.savez_compressed(output, **npz)
    write_derived_table(output, npz, identity, load_sid_mapping(sid))
    print(json.dumps({"output": str(output), "identity": identity, "summary": summary},
                     indent=1))
    return 0


def write_trace_from_shards(generation: Path, *, arm: str, checkpoint: Path,
                            config: dict, trace_dir: Path) -> Path:
    """Merge the per-rank traces captured by the actual test beam search.

    Issue #371: no independent second decode. Every rank writes its own trace shard
    during evaluate(); this function sorts them by global_row, verifies the archived
    predictions row-for-row and rank-for-rank, and writes the canonical trace.
    """
    generation = Path(generation).resolve()
    shards = sorted(Path(trace_dir).glob("rank*.npz"))
    if not shards:
        raise SystemExit("no decode-trace shards under " + str(trace_dir))
    collected = {}
    for shard in shards:
        with np.load(shard) as data:
            for key in data.files:
                collected.setdefault(key, []).append(np.asarray(data[key]))
    npz = {key: np.concatenate(values) for key, values in collected.items()}
    order = np.argsort(npz["global_row"].astype(np.int64), kind="stable")
    npz = {key: value[order] for key, value in npz.items()}
    for key in ("target_item", "hit", "item_rank", "sid_in_final", "sid_final_rank", "forced_hit"):
        if key in npz:
            npz[key] = npz[key].astype(np.int64)
    archived = load_archived_predictions(generation)
    archived_rank = np.array([row["target_rank"] if row["target_rank"] is not None else -1
                              for row in archived], dtype=np.int64)
    archived_global = np.array([int(row["global_row"]) for row in archived], dtype=np.int64)
    if not np.array_equal(npz["global_row"].astype(np.int64), archived_global):
        raise SystemExit("in-test trace rows do not align with the archived predictions")
    if "target_item" not in npz or "target_sid" not in npz:
        raise SystemExit("trace lacks target_item/target_sid identity")
    archived_item = np.array([int(row["target_item"]) for row in archived], dtype=np.int64)
    if not np.array_equal(npz["target_item"].astype(np.int64), archived_item):
        raise SystemExit("trace target_item disagrees with archived predictions")
    archived_sid = np.array([list(map(int, row["target_sid"][:4])) for row in archived], dtype=np.int64)
    if npz["target_sid"].shape != archived_sid.shape:
        raise SystemExit("trace target_sid shape disagrees with archived predictions")
    if not np.array_equal(npz["target_sid"].astype(np.int64), archived_sid):
        raise SystemExit("trace target_sid disagrees with archived predictions")
    rank_diff = int((npz["item_rank"] != archived_rank).sum())
    if rank_diff:
        raise SystemExit("in-test trace does not reproduce the archived ranks (%d mismatches)" % rank_diff)
    stage = np.full(len(npz["hit"]), -1, dtype=np.int64)
    alive = np.ones(len(stage), dtype=bool)
    for index in range(1, 4):
        lost = alive & ~npz[f"L{index}_survived"].astype(bool)
        stage[lost] = index - 1
        alive &= ~lost
    lost_final = alive & ~npz["sid_in_final"].astype(bool)
    stage[lost_final] = 3
    stage_names = ("step1", "step2", "step3", "final20")
    summary = {
        "rows": int(len(npz["hit"])),
        "r10": float(npz["hit"].mean()),
        "forced_first_hit_rate": None,
        "sid_in_final_rate": float(npz["sid_in_final"].mean()),
        "stage_counts": {stage_names[i]: int((stage == i).sum()) for i in range(4)},
        "stage_share": {stage_names[i]: float((stage == i).mean()) for i in range(4)},
        "survived_all": float((stage == -1).mean()),
        "L1_rank_median": float(np.median(npz["L1_rank"])),
        "rank_mismatches": rank_diff,
    }
    final = json.loads((generation / "test_final.json").read_text())
    identity = {
        "schema": "genrec.decode_trace/1",
        "arm": arm,
        "generation": str(generation.relative_to(REPO)),
        "sid_sha256": final["sid_sha256"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "beam_size": 20,
        "infer_batch": int(config.get("infer_size") or BATCH),
        "rows": summary["rows"],
        "r10": summary["r10"],
        "rank_mismatches": rank_diff,
        "capture": "actual test beam search (issue #371)",
        "forced_hit_available": False,
        "sid_namespace": "token(raw+1)",
        "sid_path": str(final["sid_path"]),
    }
    npz["identity_json"] = np.array(json.dumps(identity, sort_keys=True))
    npz["summary_json"] = np.array(json.dumps(summary, sort_keys=True))
    output = generation / "decode_trace.npz"
    np.savez_compressed(output, **npz)
    write_derived_table(output, npz, identity, load_sid_mapping(final["sid_path"]))
    print(json.dumps({"output": str(output), "identity": identity, "summary": summary}, indent=1))
    return output


def record_with_model(generation: Path, *, arm: str, t5, dataset, collator, loader_cls,
                      config: dict, device, checkpoint: Path) -> Path:
    """In-test recorder (issue: record during the Stage3 test instead of a separate replay).

    Mirrors main()'s loop with the already-loaded model and test dataset. The archived
    predictions written by the same test run are the identity check (0 rank mismatches).
    """
    generation = Path(generation).resolve()
    final = json.loads((generation / "test_final.json").read_text())
    archived = load_archived_predictions(generation)
    archived_rank = np.array([row["target_rank"] if row["target_rank"] is not None else -1
                              for row in archived], dtype=np.int64)
    archived_global = np.array([int(row["global_row"]) for row in archived], dtype=np.int64)
    from gpu_selection import build_code_tables, select_items
    loader = loader_cls(dataset, batch_size=trace_batch_size(config),
                        shuffle=False, sample_collator=collator,
                        max_token_seq_len=dataset.max_token_seq_len, include_seen=True,
                        num_workers=0, pin_memory=True)
    code_keys, code_items = build_code_tables(dataset.code_to_item, dataset.max_sid_token, device)
    n_items = int(max(dataset.item_to_code.keys())) + 1
    fallback = torch.tensor(list(dataset.fallback_item_ids), dtype=torch.long, device=device)
    collected = {key: [] for key in ("L1_rank", "L2_rank", "L3_rank", "L1_beam", "L2_beam",
                                     "L3_beam", "L1_survived", "L2_survived", "L3_survived",
                                     "L1_parent_score", "L2_parent_score", "L3_parent_score",
                                     "L1_token_lp", "L2_token_lp", "L3_token_lp",
                                     "L1_cut", "L2_cut", "L3_cut",
                                     "L1_sib", "L2_sib", "L3_sib",
                                     "L1_gap", "L2_gap", "L3_gap")}
    arrays = {key: [] for key in ("global_row", "target_item", "target_sid", "hit", "item_rank",
                                  "sid_in_final", "sid_final_rank", "forced_hit")}
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        target_tokens = batch["labels"][:, :dataset.n_digit]
        target_items = batch["target_item"].to(device)
        seen_items = batch["seen_item_ids"].to(device)
        seen_mask = batch["seen_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_tokens, trace, in_final, final_rank = traced_search(
                t5, input_ids, attention_mask, target_tokens,
                beam_size=20, n_digit=dataset.n_digit,
                eos_token_id=t5.config.eos_token_id,
                pad_token_id=t5.config.pad_token_id,
                decoder_start_token_id=t5.config.decoder_start_token_id)
            forced_tokens, _, _, _ = traced_search(
                t5, input_ids, attention_mask, target_tokens,
                beam_size=20, n_digit=dataset.n_digit,
                eos_token_id=t5.config.eos_token_id,
                pad_token_id=t5.config.pad_token_id,
                decoder_start_token_id=t5.config.decoder_start_token_id, force_first=True)
        selected, _ = select_items(out_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items,
                                   n_items, 10, seen_items=seen_items, seen_mask=seen_mask,
                                   fallback=fallback, max_token=dataset.max_sid_token)
        hit = selected.eq(target_items.unsqueeze(1))
        hit_any = hit.any(dim=1)
        rank = torch.where(hit_any, hit.float().argmax(dim=1),
                           torch.full_like(target_items, -1))
        forced, _ = select_items(forced_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items,
                                 n_items, 10, seen_items=seen_items, seen_mask=seen_mask,
                                 fallback=fallback, max_token=dataset.max_sid_token)
        forced_hit = forced.eq(target_items.unsqueeze(1)).any(dim=1)
        arrays["global_row"].append(batch["global_row"].numpy() if "global_row" in batch else
                                    np.arange(len(hit_any)) + (len(np.concatenate(arrays["hit"])) if arrays["hit"] else 0))
        arrays["target_item"].append(target_items.cpu().numpy())
        arrays["target_sid"].append(target_tokens.detach().cpu().numpy().astype(np.int64))
        arrays["hit"].append(hit_any.cpu().numpy())
        arrays["item_rank"].append(rank.cpu().numpy())
        arrays["sid_in_final"].append(in_final)
        arrays["sid_final_rank"].append(final_rank)
        arrays["forced_hit"].append(forced_hit.cpu().numpy())
        for key in collected:
            collected[key].append(trace[key])
    order = np.argsort(np.concatenate(arrays["global_row"]).astype(np.int64), kind="stable")
    npz = {key: np.concatenate(values)[order] for key, values in {**collected, **arrays}.items()}
    for key in ("target_item", "target_sid", "hit", "item_rank", "sid_in_final", "sid_final_rank", "forced_hit"):
        npz[key] = npz[key].astype(np.int64)
    if not np.array_equal(npz["global_row"].astype(np.int64), archived_global):
        raise SystemExit("in-test rows do not align with the archived predictions")
    rank_diff = int((npz["item_rank"] != archived_rank).sum())
    if rank_diff:
        raise SystemExit("in-test trace does not reproduce the archived ranks (%d mismatches)" % rank_diff)
    stage = np.full(len(npz["hit"]), -1, dtype=np.int64)
    alive = np.ones(len(stage), dtype=bool)
    for index in range(1, 4):
        lost = alive & ~npz[f"L{index}_survived"].astype(bool)
        stage[lost] = index - 1
        alive &= ~lost
    lost_final = alive & ~npz["sid_in_final"].astype(bool)
    stage[lost_final] = 3
    stage_names = ("step1", "step2", "step3", "final20")
    summary = {
        "rows": int(len(npz["hit"])), "r10": float(npz["hit"].mean()),
        "forced_first_hit_rate": float(npz["forced_hit"].mean()),
        "sid_in_final_rate": float(npz["sid_in_final"].mean()),
        "stage_counts": {stage_names[i]: int((stage == i).sum()) for i in range(4)},
        "stage_share": {stage_names[i]: float((stage == i).mean()) for i in range(4)},
        "survived_all": float((stage == -1).mean()),
        "L1_rank_median": float(np.median(npz["L1_rank"])),
        "rank_mismatches": rank_diff, "recorded_in_test": True,
    }
    identity = {
        "schema": "genrec.decode_trace/1", "arm": arm,
        "generation": str(generation.relative_to(REPO)),
        "sid_sha256": final["sid_sha256"], "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint), "beam_size": 20, "infer_batch": BATCH,
        "rows": summary["rows"], "r10": summary["r10"], "rank_mismatches": rank_diff,
        "recorded_in_test": True, "sid_path": str(final["sid_path"]),
    }
    npz["identity_json"] = np.array(json.dumps(identity, sort_keys=True))
    npz["summary_json"] = np.array(json.dumps(summary, sort_keys=True))
    output = generation / "decode_trace.npz"
    np.savez_compressed(output, **npz)
    write_derived_table(output, npz, identity, load_sid_mapping(final["sid_path"]))
    print(json.dumps({"output": str(output), "summary": summary}, indent=1))
    return output


if __name__ == "__main__":
    raise SystemExit(main())
