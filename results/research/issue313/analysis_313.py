"""Issue #313: trace the Stage2 SID collapse after the conditional-L2 aux activation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
ARMS = {
    "auxC": ("TIGER_2018_auxC_rq", "stage2_35729a2592e74e58ab8b99f5e062b06a"),
    "auxM": ("TIGER_2018_auxM_rq", "stage2_4ccc54b6eb854e81b18fdd1cfff1f8e0"),
}
REFERENCE_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
N_ITEMS = 9922


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name: str):
    tree = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC_rq"
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(name, tree / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def metrics_epochs(path: Path) -> dict:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    trains = [row for row in rows if row.get("event") == "train"]
    collision = {int(row["epoch"]): float(row.get("collision", float("nan")))
                 for row in trains if "collision" in row}
    return {"rows": len(trains),
            "first_epoch": int(trains[0]["epoch"]) if trains else None,
            "last_epoch": int(trains[-1]["epoch"]) if trains else None,
            "collision": collision,
            "epoch500": collision.get(500), "epoch501": collision.get(501),
            "max_epoch": max(collision, key=collision.get) if collision else None,
            "max_collision": max(collision.values()) if collision else None,
            "epoch_first_gt_040": next((e for e in sorted(collision) if collision[e] > 0.4), None),
            "epoch_first_gt_090": next((e for e in sorted(collision) if collision[e] > 0.9), None)}


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = load_module("r313")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    ref = json.loads(REFERENCE_SID.read_text())
    label_counts = Counter()
    for item in range(N_ITEMS):
        label_counts[(ref[str(item)][0], ref[str(item)][1])] += 1
    per_l1 = {}
    for (l1, l2), count in label_counts.items():
        per_l1.setdefault(l1, []).append(count)
    entropy = []
    for l1, counts in per_l1.items():
        total = sum(counts)
        p = np.array(counts) / total
        entropy.append(float(-(p * np.log2(p)).sum()))
    report = {"schema": "genrec.issue313.analysis/1", "arms": {},
              "label_concentration": {
                  "l1_codes": len(per_l1),
                  "mean_legal_l2": float(np.mean([len(c) for c in per_l1.values()])),
                  "mean_entropy_bits": float(np.mean(entropy)),
                  "max_entropy_bits": float(np.log2(max(len(c) for c in per_l1.values())))},
              "evidence_limits": [
                  "only the final checkpoint is retained; no intermediate checkpoints",
                  "the per-epoch collision comes from the training metrics stream",
                  "the calibration batch was drawn at init; the activation happens at epoch 501 "
                  "on the epoch's pair batch, which cannot be replayed exactly",
              ]}
    frame = pq.read_table(TRAIN, columns=["seen_history", "target"]).to_pylist()
    pairs = []
    for row in frame:
        history = row["seen_history"]
        if history is None or len(history) == 0 or row["target"] is None:
            continue
        pairs.append((int(history[-1]), int(row["target"])))
    pairs = np.array(pairs, dtype=np.int64)
    generator = torch.Generator().manual_seed(module.SEED)
    fixed = pairs[torch.randint(0, len(pairs), (2048,), generator=generator).numpy()]
    src = torch.from_numpy(fixed[:, 0]).to(device)
    tgt = torch.from_numpy(fixed[:, 1]).to(device)
    calib = json.loads((REPO / "results/research/issue312/CALIBRATION_312.json").read_text())
    report["calibration"] = calib
    report["activation_epoch"] = module.RAMP_START_EPOCH + 1
    for name, (arm, run_id) in ARMS.items():
        result = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result"
        log = result / "logs/training_metrics.jsonl"
        entry = {"run_id": run_id, "sid_sha256": sha(result / "item_sids.json"),
                 "ckpt_sha256": sha(result / "rqvae_best.pth"),
                 "metrics": metrics_epochs(log)}
        state = torch.load(result / "rqvae_best.pth", map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        tokens = np.load(result / "sids_for_hgrec.npy") if (result / "sids_for_hgrec.npy").is_file() else None
        sid = json.loads((result / "item_sids.json").read_text())
        sid_tokens = np.array([sid[str(i)][:3] for i in range(N_ITEMS)], dtype=np.int64)
        occupancy = {}
        for level in range(3):
            counts = Counter(sid_tokens[:, level].tolist())
            values = np.array(list(counts.values()), dtype=float)
            occupancy[level] = {"distinct": len(counts),
                                "max_share": float(values.max() / len(sid_tokens)),
                                "top3_share": float(np.sort(values)[-3:].sum() / len(sid_tokens))}
        entry["occupancy"] = occupancy
        # soft-assignment concentration of the encoder output
        model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            encoded = model.encoder(all_emb.to(device))
            codebook = model.rq.vq_layers[0].get_code_embs()
            d2 = (encoded.pow(2).sum(1, keepdim=True) - 2 * encoded @ codebook.t()
                  + codebook.pow(2).sum(1, keepdim=True).t())
            nearest = d2.argmin(dim=1)
            nearest_counts = Counter(nearest.cpu().tolist())
            values = np.array(list(nearest_counts.values()), dtype=float)
            temperature = float(d2.min(dim=1).values.median())
            soft = torch.softmax(-d2 / temperature, dim=1)
        entry["soft_assignment"] = {
            "temperature": temperature,
            "nearest_distinct": len(nearest_counts),
            "nearest_max_share": float(values.max() / len(sid_tokens)),
            "mean_max_soft": float(soft.max(dim=1).values.mean()),
            "mean_entropy": float(-(soft * torch.log(soft.clamp_min(1e-12))).sum(1).mean()),
        }
        # the §89 vector measurements on the exported SID
        sys.path.insert(0, str(REPO / "tools/research/stage2"))
        import sid_quality  # noqa: E402
        layers = sid_quality._encoder_layers(state)
        tables = sid_quality._codebook_tables(state)
        error, effective_rank = sid_quality.measure_vectors(embeddings, layers, tables, sid_tokens)
        entry["vector_measure"] = {"quant_error": float(error),
                                   "effective_rank": float(effective_rank)}
        # gradient replay at the final state on the fixed batch
        head = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
        head.load_state_dict(torch.load(result / "aux_head.pth", map_location=device))
        batch = all_emb[torch.cat((src.cpu(), tgt.cpu()))].to(device)
        residuals = module._residuals_with_trace(model, batch)
        behavior = module.behavior_contrastive_loss(residuals, src, tgt)
        aux = module.aux_l2_branch(residuals[0][: len(src)], src, tgt, head)
        model.zero_grad(set_to_none=True)
        behavior.backward(retain_graph=True)
        native_grads = torch.cat([p.grad.detach().flatten() for p in model.encoder.parameters()
                                  if p.grad is not None])
        native_norm = float(native_grads.norm())
        model.zero_grad(set_to_none=True)
        aux.backward()
        aux_grads = torch.cat([p.grad.detach().flatten() for p in model.encoder.parameters()
                               if p.grad is not None])
        aux_norm = float(aux_grads.norm())
        cosine = float(torch.dot(native_grads, aux_grads) / (native_grads.norm() * aux_grads.norm())
                       ) if native_norm and aux_norm else None
        entry["gradient_replay"] = {"native_norm": native_norm, "aux_norm": aux_norm,
                                    "cosine": cosine,
                                    "aux_over_native": aux_norm / native_norm if native_norm else None,
                                    "batch": 2048, "seed": module.SEED}
        report["arms"][name] = entry
        del model, head, residuals
        torch.cuda.empty_cache()
    (OUT / "ANALYSIS_313.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
