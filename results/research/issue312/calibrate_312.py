"""Issue #312: calibrate the shared auxiliary coefficient (training data only)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC_rq"
GRADIENT_BUDGET = 0.02
SEED = 42
PAIR_BATCH = 2048


def main() -> int:
    sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r312_cal", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r312_cal"] = module
    spec.loader.exec_module(module)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings).to(device)
    train_frame = __import__("pandas").read_parquet(
        REPO / "results/stage0_build_parquet_2018/train.parquet",
        columns=["seen_history", "target"])
    pair_dataset = module.TransitionPairs(train_frame)
    generator = torch.Generator().manual_seed(SEED)
    pairs = pair_dataset[torch.randint(0, len(pair_dataset), (PAIR_BATCH,), generator=generator)]
    source_ids, target_ids = pairs[:, 0].to(device), pairs[:, 1].to(device)

    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    if module.XAVIER_INIT:
        module.initialize_tiger_weights(model)
    model.aux = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
    model.train()
    pair_batch = all_emb[torch.cat((source_ids, target_ids)).cpu()]
    residuals = module._residuals_with_trace(model, pair_batch)
    behavior = module.behavior_contrastive_loss(residuals, source_ids, target_ids)
    item_batch = all_emb[torch.randperm(len(all_emb), generator=generator)[: module.BATCH_SIZE_PER_RANK].cpu()]
    reconstructed, quant_loss, _, _ = model(item_batch)
    native, _recon = model.compute_loss(item_batch, reconstructed, quant_loss)
    total_native = native + behavior
    model.zero_grad(set_to_none=True)
    total_native.backward(retain_graph=True)
    native_grad = float(torch.sqrt(sum((p.grad.detach().pow(2).sum() for p in model.encoder.parameters()
                                        if p.grad is not None))))
    model.zero_grad(set_to_none=True)
    aux = module.aux_l2_branch(residuals[0][: source_ids.shape[0]], source_ids, target_ids, model.aux)
    aux.backward()
    aux_grad = float(torch.sqrt(sum((p.grad.detach().pow(2).sum() for p in model.encoder.parameters()
                                     if p.grad is not None))))
    coefficient = GRADIENT_BUDGET * native_grad / max(aux_grad, 1e-12)
    calibration = {
        "schema": "genrec.issue312.calibration/1",
        "native_loss": float(total_native.detach()),
        "native_encoder_grad": native_grad,
        "aux_encoder_grad": aux_grad,
        "gradient_budget": GRADIENT_BUDGET,
        "lambda": coefficient,
        "seed": SEED,
        "pair_batch": PAIR_BATCH,
        "table_sha256": hashlib.sha256((OUT / "AUX_TABLE_312.npz").read_bytes()).hexdigest(),
        "weight_column": "w_cooc",
        "note": "lambda = budget * native_grad / aux_grad measured at init with the control (cooc) weights; shared by both arms",
    }
    (OUT / "CALIBRATION_312.json").write_text(json.dumps(calibration, indent=1, sort_keys=True) + "\n")
    print(json.dumps(calibration, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
