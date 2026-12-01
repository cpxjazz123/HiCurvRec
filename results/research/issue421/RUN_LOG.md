# Issue #421 - rank path and batch semantics

- New `stage3_T5Train/trace_identity.py::trace_identity` builds every rank receipt from
  `config["log_path"]/dataset_name/cur_time` (shared), never rank0-only `log_path`.
- `batch_size_per_rank` is the actual per-rank `config["batch_size"]` (1024);
  `global_batch_size = local * world_size * accumulation` (4096 for world4/acc1).
- Stage3 identity and rank0 manifest both use the helper; a four-rank pre-training guard rejects
  local batch !=1024 or accumulation !=1.
- Unit test calls the production helper with rank=1, log_path absent from the function signature,
  world4/local1024/acc1 and asserts run_id/generation, 1024 and 4096.
- Merge tests still pass (valid/duplicate/rank/mixed checkpoint). No retrain, replay or test rerun.
