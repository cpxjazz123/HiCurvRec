"""Convert the PAT v2 skeleton into the CARD NU-RQ-VAE trainer (issue #961)."""
from __future__ import annotations

from pathlib import Path

p = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE/reproduce/TIGER_2018_card_rq/train_rqvae.py"
s = p.read_text()


def rep(old: str, new: str, label: str) -> None:
    global s
    if old not in s:
        raise SystemExit("missing anchor: " + label)
    s = s.replace(old, new)


rep('ARM_NAME = "TIGER_2018_pat_rq"', 'ARM_NAME = "TIGER_2018_card_rq"', "arm")
rep('import diagnostics\n', '', "diagnostics import")
rep('from pat import PATRegularizer\n', '', "pat import")
rep('''# PAT (arXiv:2612.08742v1); PAT_LAMBDA=0 disables the term completely.
PAT_LAMBDA          = CONFIG.PAT_LAMBDA
PAT_TAU             = CONFIG.PAT_TAU
PAT_KC              = CONFIG.PAT_KC''', '''# CARD NUQ weight (arXiv:2604.26427v1); 0 disables the loss term.
CARD_NUQ_WEIGHT     = CONFIG.CARD_NUQ_WEIGHT''', "constants")

start, end = s.index('def train_epoch('), s.index('def main(')
s = s[:start] + '''def train_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    grad_clip: float,
    *,
    audit: dict | None = None,
    audit_batches: int = 5,
) -> dict:
    """One epoch with one optimizer and scheduler step per mini-batch.

    CARD's NUQ consistency term rides the real forward path; ``CARD_NUQ_WEIGHT=0``
    skips it and leaves the forward/backward otherwise bitwise unchanged.
    """
    model.train()
    totals = {"loss": 0.0, "reconstruction": 0.0, "quantization": 0.0, "nuq": 0.0}
    steps = 0
    audit_left = int(audit_batches) if audit is not None else 0
    core_parameters = _named_parameters(model, ("encoder", "nvq", "rq", "decoder"))
    for row in loader:
        batch = row[0] if isinstance(row, (tuple, list)) else row
        batch = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        reconstructed, quant_parts, _, _, nuq_loss = model(batch, return_nuq=True)
        loss, components = CRITERION(reconstructed, batch, quant_parts)
        components = dict(components)
        components["nuq"] = nuq_loss.detach()
        if CARD_NUQ_WEIGHT > 0:
            loss = loss + CARD_NUQ_WEIGHT * nuq_loss
        if not torch.isfinite(loss):
            raise RuntimeError("RQ-VAE loss became non-finite at step %d" % steps)
        if audit is not None and audit_left > 0:
            terms = {"reconstruction": components["reconstruction"],
                     "quantization": components["quantization"]}
            if CARD_NUQ_WEIGHT > 0:
                terms["nuq"] = CARD_NUQ_WEIGHT * nuq_loss
            total_norm = _gradient_norm(loss, core_parameters)
            shares = {}
            for name, term in terms.items():
                norm = _gradient_norm(term, core_parameters)
                shares[name] = norm / total_norm if total_norm > 0 else 0.0
            audit.setdefault("batches", []).append({
                "step": steps,
                "losses": {name: float(term.detach()) for name, term in terms.items()},
                "grad_norm_share": shares,
            })
            audit_left -= 1
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        totals["loss"] += float(loss.detach())
        totals["reconstruction"] += float(components["reconstruction"].detach())
        totals["quantization"] += float(components["quantization"].detach())
        totals["nuq"] += float(nuq_loss.detach())
        steps += 1
    steps = max(steps, 1)
    return {"loss": totals["loss"] / steps,
            "reconstruction": totals["reconstruction"] / steps,
            "quantization": totals["quantization"] / steps,
            "nuq": totals["nuq"] / steps,
            "steps": float(steps)}


''' + s[end:]

rep('''    # PAT Eq. (token-popularity-mass): pop_i counts training interactions of
    # item i; mean-normalised over the full item corpus so sum_i pop_bar_i=|I|.
    target_counts = train_frame["target"].value_counts()
    pop_all = np.zeros(len(embeddings), dtype=np.float32)
    pop_all[target_counts.index.to_numpy(dtype=np.int64)] = target_counts.to_numpy(
        dtype=np.float32)
    if not np.isfinite(pop_all).all() or pop_all.sum() <= 0:
        raise ValueError("item popularity is not a finite positive mass")
    pop_bar_np = pop_all / float(pop_all.mean())

''', '', "pop block")
rep('    train_dataset = TensorDataset(train_embeddings, torch.from_numpy(train_ids))',
    '    train_dataset = TensorDataset(train_embeddings)', "dataset")
rep('''            commit_weight=1.0, pat_enabled=bool(PAT_LAMBDA > 0),
            pat_lambda=PAT_LAMBDA, pat_tau=PAT_TAU, pat_kc=PAT_KC,
            pat_corpus_items=len(embeddings), pat_schedule="rho=2^(-|B|/|I|)")''',
    '''            commit_weight=1.0, card_transform="kumaraswamy",
            card_nuq_weight=CARD_NUQ_WEIGHT)''', "train_start")
rep('''    pat = None
    pop_tensor = torch.from_numpy(pop_bar_np).to(device)
    if PAT_LAMBDA > 0:
        pat = PATRegularizer(
            CODEBOOK_NUM, tuple(config.codebook_size), lam=PAT_LAMBDA,
            tau=PAT_TAU, k_c=PAT_KC, corpus_items=len(embeddings)).to(device)
        if rank == 0:
            print("[PAT] enabled lambda=%g tau=%g Kc=%d H=%d rho=%.6f"
                  % (PAT_LAMBDA, PAT_TAU, PAT_KC, len(embeddings),
                     2.0 ** (-float(BATCH_SIZE_PER_RANK * world_size) / len(embeddings))),
                  flush=True)
''', '', "pat block")
rep('''                            audit=scale_audit if epoch == 1 else None,
                            pat=pat, pop_bar=pop_tensor)
        losses = [stats["loss"]]
        recons = [stats["reconstruction"]]
        quantizations = [stats["quantization"]]
        pat_pops = [stats.get("pat_pop", 0.0)]''',
    '''                            audit=scale_audit if epoch == 1 else None)
        losses = [stats["loss"]]
        recons = [stats["reconstruction"]]
        quantizations = [stats["quantization"]]
        nuqs = [stats.get("nuq", 0.0)]''', "train call")
rep('''        local_pat = torch.tensor(float(np.sum(pat_pops)), device=device)
        if world_size > 1:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_recon, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_quant, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_pat, op=dist.ReduceOp.SUM)
        avg_loss = float(local_loss.item()) / max(world_size, 1)
        avg_recon = float(local_recon.item()) / max(world_size, 1)
        avg_quant = float(local_quant.item()) / max(world_size, 1)
        avg_pat = float(local_pat.item()) / max(world_size, 1)''',
    '''        local_nuq = torch.tensor(float(np.sum(nuqs)), device=device)
        if world_size > 1:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_recon, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_quant, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_nuq, op=dist.ReduceOp.SUM)
        avg_loss = float(local_loss.item()) / max(world_size, 1)
        avg_recon = float(local_recon.item()) / max(world_size, 1)
        avg_quant = float(local_quant.item()) / max(world_size, 1)
        avg_nuq = float(local_nuq.item()) / max(world_size, 1)''', "all_reduce")
rep('loss=avg_loss, recon=avg_recon, quant=avg_quant, pat=avg_pat, lr=cur_lr, epoch_time_s=epoch_time_s, cumulative_time_s=round(time.time() - _T0, 3))',
    'loss=avg_loss, recon=avg_recon, quant=avg_quant, nuq=avg_nuq, lr=cur_lr, epoch_time_s=epoch_time_s, cumulative_time_s=round(time.time() - _T0, 3))',
    "non-eval record")
rep('rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon, quant=avg_quant, pat=avg_pat, lr=cur_lr,',
    'rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon, quant=avg_quant, nuq=avg_nuq, lr=cur_lr,',
    "eval record")

_i = s.index('                pop_metrics = diagnostics.popularity_diagnostics(')
_j = s.index('                )\n        finally:', _i)
_eval_new = '''                print(
                    f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                    f"nuq={avg_nuq:.6f} lr={cur_lr:.3e} raw_unique={raw_unique}/{len(raw_tokens)} "
                    f"collision={collision_v:.6f} time={epoch_time_s}s",
                    flush=True,
                )
                _record(
                    rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon, quant=avg_quant, nuq=avg_nuq, lr=cur_lr,
                    epoch_time_s=epoch_time_s,
                    cumulative_time_s=round(time.time() - _T0, 3),
                    raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                )'''
s = s[:_i] + _eval_new + s[_j + len('                )'):]
rep('''    final_collision = float("inf")
    final_raw_unique = 0
    final_pop_metrics = None''', '''    final_collision = float("inf")
    final_raw_unique = 0''', "final vars")
rep('''                "selection": "final_epoch",
                "pat": ({
                    "lambda": PAT_LAMBDA,
                    "tau": PAT_TAU,
                    "k_c": PAT_KC,
                    "corpus_items": len(embeddings),
                    "ema_readout": pat.readout().detach().cpu(),
                    "last_batch": pat.last_readout,
                } if pat is not None else None),
                "popularity": final_pop_metrics,
            },''',
    '''                "selection": "final_epoch",
                "card": {"transform": "kumaraswamy",
                         "nuq_weight": CARD_NUQ_WEIGHT},
            },''', "checkpoint")
rep('popularity=final_pop_metrics, pat_last_batch=(pat.last_readout if pat is not None else None))',
    ')', "train_end")

p.write_text(s)
print("trainer rewritten")
