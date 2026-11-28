from pathlib import Path
p = Path('train_rqvae.py'); s = p.read_text()
s = s.replace('ARM_NAME = "TIGER_r48c10_rq"', 'ARM_NAME = "TIGER_r48c10a_rq"')
s = s.replace('ARM_VARIANT = "R48C10"', 'ARM_VARIANT = "R48C10A"')
s = s.replace('BATCH_SIZE_PER_RANK = 16384      # Issue #290: the original r48k2 global batch (4 x 4096) with one visible GPU',
              'BATCH_SIZE_PER_RANK = 4096       # Issue #290: the historical per-rank batch; the four-rank gradient is accumulated')
s = s.replace("""    total_steps = max(1, EPOCHS * len(loader))
    warmup_steps = max(0, WARMUP_EPOCHS * len(loader))""",
"""    # Issue #290: the single-card transcription of the four-rank protocol — one optimizer step per
    # epoch over the accumulated per-rank batches (the gradient of the four-rank mean), and one pair
    # batch per epoch (the historical per-rank contrastive pool).
    total_steps = max(1, EPOCHS)
    warmup_steps = max(0, WARMUP_EPOCHS)""")
s = s.replace("""        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, quant_loss, _, _ = model(batch)
            # === DDP 包装下, 通过 .module 调 compute_loss (避免 DDP all_reduce 干扰) ===
            loss, recon_loss = raw_module.compute_loss(batch, reconstructed, quant_loss)
            behavior_loss = torch.zeros((), device=device)
            if epoch_weight > 0.0:
                pairs = next(pair_cycle).to(device, non_blocking=True)
                source_ids, target_ids = pairs[:, 0], pairs[:, 1]
                pair_batch = all_embeddings[
                    torch.cat((source_ids, target_ids)).cpu()
                ].to(device, non_blocking=True)
                residuals = _residuals_with_trace(raw_module, pair_batch)
                behavior_loss = behavior_contrastive_loss(
                    residuals, source_ids, target_ids
                )
                loss = loss + epoch_weight * behavior_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            loss.backward()
            if GRADIENT_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
            behaviors.append(float(behavior_loss.detach()))""",
"""        optimizer.zero_grad(set_to_none=True)
        n_chunks = max(1, len(loader))
        behavior_loss = torch.zeros((), device=device)
        if epoch_weight > 0.0:
            # one pair batch per epoch: the historical per-rank contrastive pool
            pairs = next(pair_cycle).to(device, non_blocking=True)
            source_ids, target_ids = pairs[:, 0], pairs[:, 1]
            pair_batch = all_embeddings[
                torch.cat((source_ids, target_ids)).cpu()
            ].to(device, non_blocking=True)
            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            reconstructed, quant_loss, _, _ = model(batch)
            # === DDP 包装下, 通过 .module 调 compute_loss (避免 DDP all_reduce 干扰) ===
            loss, recon_loss = raw_module.compute_loss(batch, reconstructed, quant_loss)
            if not torch.isfinite(loss):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            # the four-rank mean = the mean of the per-rank batch means
            (loss / n_chunks).backward()
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
        if epoch_weight > 0.0:
            (epoch_weight * behavior_loss).backward()
        if GRADIENT_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        optimizer.step()
        scheduler.step()
        behaviors.append(float(behavior_loss.detach()))""")
p.write_text(s)
print('patched accumulation')
