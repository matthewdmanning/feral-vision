# Albumentations Best Practices

Albumentations maintains its own internal random state that is completely independent from global random seeds. This design choice ensures:

## Saving and Loading Pipelines

For perfect reproducibility across different environments or time, save your pipeline configuration:

## Save pipeline configuration

A.save(transform, 'augmentation_pipeline.json')

## Load the exact same pipeline later

transform = A.load('augmentation_pipeline.json')
Note: The loaded pipeline will have the same seed as the original. See the Serialization Guide for more details.

Tracking Applied Augmentations
To debug or analyze which augmentations were actually applied, use save_applied_params:

transform = A.Compose([
    A.RandomCrop(256, 256),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
], save_applied_params=True, seed=137)

result = transform(image=image)
print(result["applied_transforms"])

## Shows exactly which transforms were applied and their parameters

For a full workflow that compares fixed seeds, replay, and per-sample applied-parameter logs, see Replay and Applied-Parameter Debugging.

Best Practices
Development vs Production:

Use fixed seeds during development and debugging
Remove seeds (or use different seeds per epoch) in production training
Always use fixed seeds for validation/test transforms if you need comparable results
Experiment Tracking:

Log the seed value in your experiment tracking system
Save the complete pipeline configuration using A.save()
Document the Albumentations version used
Track num_workers setting as it affects augmentation sequences
Testing:

Unit tests should always use fixed seeds
Integration tests may use random seeds to test robustness
Create separate test cases for both scenarios
Test with both single and multi-worker configurations
Distributed Training (Albumentations 2.0.8):

Albumentations 2.0.8 does not read the DataLoader worker seed
Each worker gets a copy of the Compose random state, so all workers start the same
Reseed each worker in worker_init_fn: call transform.set_random_seed() with torch.utils.data.get_worker_info().seed
Record the base seed that the worker seeds come from
DataLoader Configuration:

Be aware that changing num_workers changes augmentation sequences
Document your num_workers setting for reproducibility
Use consistent num_workers across experiments for comparable results
Avoid persistent_workers=True if exact reproducibility is critical (see known issue below)
Common Pitfalls
❌ Don't rely on global seeds

## This WILL NOT make Albumentations reproducible

np.random.seed(137)
random.seed(137)

transform = A.Compose([...])  ## Still random!
❌ Don't forget that each Compose call is still random

transform = A.Compose([...], seed=137)

## These will be different (but reproducible sequence)

aug1 = transform(image=img)
aug2 = transform(image=img)  ## Different augmentation!
✅ Do create new instances for identical augmentations

## If you need the exact same augmentation

transform1 = A.Compose([...], seed=137)
transform2 = A.Compose([...], seed=137)

## Now these will be identical

aug1 = transform1(image=img)
aug2 = transform2(image=img)  ## Same augmentation!
