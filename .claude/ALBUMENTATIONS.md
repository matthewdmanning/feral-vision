# Albumentations 2.0.8

The project uses Albumentations 2.0.8, the free MIT-licensed library. It is
the only augmentation library. albumentations.ai now documents AlbumentationsX,
a separate AGPL or commercial library. Its pages do not describe 2.0.8. Check
behavior in the 2.0.8 source, not on the website.

Seed facts and gaps: [random seed objects](../docs/agents/random-seed-objects.md).

## Seeds

- Every random op needs a set and recorded seed. See the
  [project rule](../docs/agents/project_instructions.md#random-seeds).
- Global seeds do not reach Albumentations. `np.random.seed` and
  `random.seed` have no effect. Each `Compose` has its own generators.
- Seed each image with `seed_augmentation_pipeline(pipeline, seed, *keys)`
  from `sightkit_learn.data.augmentations`. It returns the seed to record.
  - Offline, pass the image's relative path.
  - In a training loader, pass the epoch and the path. Each epoch then gets
    new augmentations, and the run stays repeatable.
- Do not seed with `Compose(seed=...)` or `set_random_seed` alone. Each
  transform then gets its own generator with the same seed, so transforms
  draw the same numbers. Two `p=0.5` flips apply together every time.
- Do not remove seeds for variety. Variety comes from new keys, such as the
  epoch, not from unseeded runs.

## DataLoader workers

- 2.0.8 does not read the worker seed. Each worker gets a copy of the
  `Compose` random state.
- With a fixed seed or none, workers repeat each other's augmentations.
- With `persistent_workers=False`, the default, each epoch also repeats the
  last. With `True`, epochs differ, but workers still repeat each other.
- Seeding each image from its keys avoids both, whatever the worker count.

## Noise transforms

- `GaussNoise` and `AdditiveNoise` (gaussian) call `cv2.setRNGSeed` with a
  16-bit seed, then `cv2.randn`. Each setting has at most 65,536 noise
  patterns. The call also resets OpenCV's default RNG.
- `AdditiveNoise` (uniform, laplace, beta) and `RGBShift` sample from NumPy,
  but still call `cv2.setRNGSeed`.
- `ISONoise`, `ShotNoise`, and dropouts with a random `fill` build a new
  generator from a 32-bit draw. The `Compose` seed still controls them.
- To use the full NumPy generator, subclass the transform and override only
  `get_params_dependent_on_data`. No constructor setting avoids
  `cv2.setRNGSeed`.

## Recording

- Record the base seed in the Hydra config. Hydra and MLflow store it.
- Record the per-image seed, or its keys, so any image can be rebuilt.
- `Compose(save_applied_params=True)` returns each applied transform and its
  parameters in `applied_transforms`.
- `A.save(transform, path)` and `A.load(path)` store the pipeline.
- Pixel results also depend on the OpenCV build and CPU. Record both.

## Testing

- Tests use fixed seeds.
- Test with 0 and 2 workers when a loader runs random ops.
