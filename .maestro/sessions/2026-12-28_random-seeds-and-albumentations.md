# Session: random seeds and Albumentations 2.0.8
Date: 2026-12-28

Part 3 of 3.

## Commands Run
- Explore agents read library docs and source to find every object that uses a seed, and to check whether hardware changes the results.
- Ran experiments with the locked versions: Albumentations 2.0.8, torch 2.12.1 CPU, Windows.
- An Explore agent read the 2.0.8 source to find override points for the noise transforms.

## Decisions
- Albumentations 2.0.8 is the free MIT library the project uses. Never call it deprecated. albumentations.ai documents AlbumentationsX, a separate AGPL or commercial library. Check 2.0.8 behavior in its source.
- Seed each image with `seed_augmentation_pipeline(pipeline, seed, *keys)`.
  - Offline: pass the path.
  - Training: pass the epoch and the path.
  - Variety comes from new keys, never from removing seeds.
- `derive_augmentation_seed` keeps the old seed values, so existing Variants are unchanged.
- `random_seed_objects` is essential. It is committed as `docs/agents/random-seed-objects.md`.

## Findings (Observed)
- 2.0.8 copies the `Compose` state into each DataLoader worker.
  - Workers repeat each other's augmentations.
  - Epochs repeat too, unless `persistent_workers=True`.
  - `seed=None` changes only run to run.
- `Compose(seed)` and `set_random_seed` give every transform the same seed. Two `p=0.5` flips applied together in 200 of 200 seeds.
- `set_random_state` with one shared generator fixes this.
- `GaussNoise` and Gaussian `AdditiveNoise` call `cv2.setRNGSeed` with a 16-bit seed. No constructor setting avoids it, and AlbumentationsX does the same.
- No random Albumentations op runs in a DataLoader today. Offline ops: `Downscale`, `GaussianBlur`, `RandomBrightnessContrast`.

## Files Changed
- PR #128 (`feat-recorded-training-seed`, with `main` merged in):
  - `data/augmentations.py`: `derive_augmentation_seed` and `seed_augmentation_pipeline`.
  - `tests/test_augmentations.py`: three tests.
  - `docs/agents/random-seed-objects.md`: new.
  - `.claude/ALBUMENTATIONS.md`: rewritten.
- `docs-image-fit-plans-and-rules`: the planning docs now have the current status, Variant publishing through #131, and a corrected worker-seeding claim.

## Open Issues
- #133: switch the offline stages to `seed_augmentation_pipeline`. This changes Variant images.
- #134: subclass the noise transforms so they draw from the NumPy generator.
- Hardware recording on #128 is not built yet.
- Seed doc gaps 1–12 remain, for example determinism flags, thread count, and the dual OpenCV pin.
- Planning docs: slices B and C are done, and slice D part 2 has not started.

## Next Steps
1. Build hardware recording on #128. Then mark it ready.
2. Fix #133 and #134, and rebuild the affected Variants under a new version.
3. Wire `seed_augmentation_pipeline` into the training loader before adding any online random op. The Dataset must receive the epoch.
