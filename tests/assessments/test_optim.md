# test_optim.py

## Module-level tests

### test_build_optimizer_binds_real_variant_and_updates_image_model

Purpose: Verify every selected optimizer variant binds model parameters and performs an update.

Load-bearing: True

Occurrence probability: 4

#### image_model

#### optimizer_cfg

### test_build_scheduler_returns_the_configured_type

Purpose: Verify every selectable scheduler configuration builds its configured type on the given optimizer.

Load-bearing: True

Occurrence probability: 3

#### image_model

#### variant

### test_build_scheduler_none_disables_scheduling

Purpose: Verify an absent scheduler configuration disables scheduling without creating a scheduler.

Load-bearing: True

Occurrence probability: 2

#### image_model

### test_loss_variants_accept_segmentation_batches_and_return_a_scalar

Purpose: Verify every selectable loss accepts batched 2D outputs and targets and returns a float32 scalar.

Load-bearing: True

Occurrence probability: 3

#### variant
