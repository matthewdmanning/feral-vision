# test_optim.py

## Module-level tests

### test_build_optimizer_binds_real_variant_and_updates_image_model

Purpose: Verify every selected optimizer variant binds model parameters and performs an update.

Load-bearing: True

Occurrence probability: 4

#### image_model

#### optimizer_cfg

### test_scheduler_variants_change_the_learning_rate

Purpose: Verify every selectable scheduler configuration produces its expected learning rate.

Load-bearing: True

Occurrence probability: 3

#### image_model

#### variant

### test_build_scheduler_none_disables_scheduling

Purpose: Verify an absent scheduler configuration disables scheduling without creating a scheduler.

Load-bearing: True

Occurrence probability: 2

#### image_model

### test_loss_variants_compute_their_mean_loss

Purpose: Verify every selectable loss configuration computes a hand-derived loss value.

Load-bearing: True

Occurrence probability: 3

#### variant
