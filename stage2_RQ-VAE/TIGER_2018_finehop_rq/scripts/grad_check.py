"""Issue #376 gradient pathway check on real data."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_DIR))
import train_rqvae as trainer  # noqa: E402
from finehop import PrefixDiffusion  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0")
    report = {"device": str(device)}
    failures = []
    report["ramp"] = {str(e): trainer.behavior_weight(e) for e in (1, 500, 750, 1000)}
    if report["ramp"]["1"] != 0.0 or abs(report["ramp"]["1000"] - trainer.BEHAVIOR_WEIGHT_MAX) > 1e-9:
        failures.append("ramp")
    trainer.set_seed(trainer.SEED)
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    frame = pd.read_parquet(trainer.TRAIN_FILE, columns=["seen_history", "target"])
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    all_embeddings = torch.from_numpy(embeddings)
    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    trainer.initialize_tiger_weights(model)
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    with torch.no_grad():
        model.init_codebook(train_embeddings.to(device))
    item_batch = train_embeddings[: trainer.BATCH_SIZE_PER_RANK].to(device)
    reconstructed, quant_loss, _, _ = model(item_batch)
    base_loss, recon_loss = model.compute_loss(item_batch, reconstructed, quant_loss)
    report["base_loss"] = float(base_loss.detach())
    report["recon_loss"] = float(recon_loss.detach())
    pairs = trainer.TransitionPairs(frame).pairs[: trainer.PAIR_BATCH_SIZE_PER_RANK]
    diffusion = PrefixDiffusion(trainer.REPO_ROOT, all_embeddings, device)
    loss, stats = diffusion.loss(model, pairs[:, 0].to(device), weight=trainer.BEHAVIOR_WEIGHT_MAX)
    report.update(stats)
    if not torch.isfinite(loss) or stats["l2_valid"] <= 0 or stats["l3_valid"] <= 0:
        failures.append("no valid layer")
    loss.backward()
    encoder = [p for p in model.encoder.parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    report["encoder_grad_params"] = len(encoder)
    if not encoder:
        failures.append("encoder grad")
    for level in (0, 1, 2):
        grad = model.rq.vq_layers[level].get_code_embs().grad
        value = 0.0 if grad is None else float(grad.abs().sum())
        report[f"codebook_{level}_grad"] = value
        if level == 0 and value != 0.0:
            failures.append("parent codebook received grad")
        if level in (1, 2) and value <= 0.0:
            failures.append(f"codebook {level} no grad")
    report["failures"] = failures
    report["status"] = "PASS" if not failures else "FAIL"
    print(json.dumps(report, indent=1))
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
