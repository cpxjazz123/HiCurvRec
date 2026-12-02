# Issue #523 mutations

| # | mutation | detector |
|---|---|---|
| A | pass `cold_curvature=True` at a warm call site | `test_trainer_passes_cold_curvature_false_at_every_call_site`; aux-only backward field gradients become `None` in `test_readout_curvature_drives_the_whole_field_from_the_aux_loss_alone` |
| B | remove `field.parameters()` from the sync/clip helper | `test_sync_helper_covers_every_head_and_field_tensor_and_the_clip`, `test_mutation_removing_field_from_the_sync_list_is_detected`, four-rank different-shard smoke |
| C | remove `ricci_loss`'s `.detach()` | `test_ricci_loss_updates_the_field_but_not_the_encoder` |
| D | merge `q3` back into `z12` | `test_mutation_c_merging_q3_into_the_prefix_changes_the_readout` |
