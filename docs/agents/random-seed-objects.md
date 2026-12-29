# Objects that use random seeds

Scope: code on `origin/main` (`d760ff3`, rows rechecked at `97210ac`), branch
`origin/feat-recorded-training-seed` (`ccfd990`), and PR #131
(`dev/nifty-pascal-tc9ofx`). Date: 2026-12-28.

Requirement: define and record every seed used by an operation that changes
data or model training.

Locked versions: torch 2.12.1, torchvision 0.27.1, ultralytics 8.4.184,
transformers 5.20.2, albumentations 2.0.8, albucore 0.0.24, numpy 2.5.0,
OpenCV 4.13 headless, fiftyone 1.22.1, Python 3.12.

Source flags: **Observed** (ran it here), **Context7**, **Web search**,
**Unverified**. This machine has CPU-only torch, so no CUDA claim is Observed.

## Key facts

- torch 2.12.1 seeds its global generator differently in each process
  (Observed). Unseeded torch randomness changes on every run.
- On `origin/main`, only Albumentations is seeded. Nothing calls
  `torch.manual_seed` or passes a DataLoader `generator`.
- Models are built on CPU, then moved with `.to(device)`
  (`training/trainer.py:107,335`). Head init uses the CPU generator.
- The project uses Albumentations 2.0.8, the free MIT-licensed library.
  albumentations.ai now documents AlbumentationsX, a separate AGPL or
  commercial library. Its pages do not describe 2.0.8. For example,
  AlbumentationsX reseeds each DataLoader worker; 2.0.8 does not (Observed
  in source of both). Read the 2.0.8 source, not the website.
- In 2.0.8, `Compose(seed)` and `set_random_seed` give each transform its own
  generator with the same seed. Transforms then draw the same numbers: a
  `HorizontalFlip(p=0.5)` and a `VerticalFlip(p=0.5)` applied together in
  200 of 200 seeds (Observed). `seed_augmentation_pipeline` in
  `data/augmentations.py` shares one generator instead, and returns the seed
  to record.
- In 2.0.8, each DataLoader worker gets a copy of the `Compose` random state.
  Results with 2 workers, 2 epochs, `RandomBrightnessContrast` and
  `GaussNoise` (Observed, torch 2.12.1 CPU, Windows spawn):

  | `seed` | `persistent_workers` | Workers repeat each other | Epochs repeat |
  |---|---|---|---|
  | 137 | False | Yes | Yes |
  | 137 | True | Yes | No |
  | None | False | Yes | Yes |
  | None | True | Yes | No |

  `seed=None` changes only run to run. It does not fix the repeats. Linux
  `fork` copies the same state; not run here (Unverified).
- No random Albumentations op runs in a DataLoader today. `FitImage` uses
  only fixed ops. Random ops run offline, in one process, seeded per image.
  So the repeats above do not affect current data.

## Objects

Paths are under `src/sightkit_learn/` unless noted.

| Object | Call site | Random source | Defined | Recorded | Seed branch fixes | Hardware changes the random values | Hardware changes the results | Flag |
|---|---|---|---|---|---|---|---|---|
| Albumentations `A.Compose` + `set_random_seed` (offline stage) | `run_augment_stage` in `data/augmentations.py` | Own `default_rng` and `random.Random`, seeded per image by `derive_augmentation_seed(seed, path)`. Each transform gets the same seed, so draws repeat across transforms | Yes, `augmentation.seed` | Hydra output only; no manifest | n/a | No | Yes, pixels (OpenCV, SimSIMD) | Web search + Observed |
| Albumentations `A.Compose` (detection variant) | `materialize_detection_variant` in `data/augmentations.py` | Same | Yes, `augmentation.seed` | Yes, `augmentation.seed` (with `name`, `ops`) in the variant manifest, written by `materialize_detection_variant.sh` (PR #131) | n/a | No | Yes, pixels | Observed (code) |
| Albumentations `A.Compose` (`FitImage`) | `data/transforms.py:169` | `seed=None`, so OS entropy | No | No | No | No | Yes, pixels | Web search |
| Albumentations `A.Compose` copied into DataLoader workers | Any `Dataset` whose transform has random ops, with `num_workers>0` | Copy of the main process `Compose` state | Only by `Compose(seed)` | No | No; the loader generator does not reach `Compose` | No | Yes, pixels | Observed |
| `GaussNoise`, `AdditiveNoise` (gaussian) | Albumentations 2.0.8 `pixel/functional.py:2400-2401,2617` | `cv2.setRNGSeed` with a 16-bit seed from the `Compose` generator, then `cv2.randn`. `AdditiveNoise` (uniform, laplace, beta) and `RGBShift` sample from NumPy but still call `cv2.setRNGSeed` | Through `Compose` | Through `Compose` | n/a | No | Yes, pixels | Observed (source) |
| `ISONoise`, `ShotNoise`; `CoarseDropout`, `Erasing`, `ConstrainedCoarseDropout`, `GridDropout`, `XYMasking` with a random `fill` | Albumentations 2.0.8 `pixel/transforms.py:2744,2765,5699,5710`; `dropout/transforms.py:136-175` | New `default_rng` from a 32-bit draw of the `Compose` generator | Through `Compose` | Through `Compose` | n/a | No | No | Observed (source) |
| FiftyOne `load_zoo_dataset` | `templates/scripts/pull_coco_train2017.py:32` | Defaults `shuffle=False`, `seed=None` | No, library default | `random_seed: null` | No | No | No | Web search; deterministic order Unverified |
| `torch.utils.data.DataLoader` shuffle (`RandomSampler`) | `training/trainer.py:482`; `data/loading.py` | Global torch generator | No | No | Yes, `loader_generator(train.seed)` | No (CPU `randperm`) | No | Observed + Web search |
| DataLoader worker seeds (`base_seed + worker_id`) | Same loaders, when `num_workers>0` | Global generator or loader `generator` | No | No | Yes, through the generator | No | No | Web search |
| `nn.Linear` / `nn.Conv2d` default init (Ultralytics new head) | `models/sources/UltralyticsAdapter.py:184,194-197` | Global CPU generator, `kaiming_uniform_` | No | No | Yes, `seed_everything` before build | No (serial CPU kernel) | No | Observed + Web search |
| Transformers `_init_weights` → `normal_` (HF new head) | `models/sources/HFAdapter.py:238,245` | Global CPU generator | No | No | Yes | Yes, AVX2 vs other CPUs, last bits | Yes, last bits | Observed (CPU ISA) + Context7 |
| torchvision / `torch.hub` builder init | `models/sources/TorchHubAdapter.py:184` | Global CPU generator | No | No | Yes, for repos using the global generator | Yes, for `normal_` inits | Yes, last bits | Observed (torchvision draws global RNG); init type Unverified |
| Dropout and train-mode random layers | `training/trainer.py:136` | Global CUDA generator (Philox) | No | No | Yes | Yes, across GPU models and vs CPU | Yes | Web search |
| cuDNN / cuBLAS algorithm choice, TF32 | Whole GPU training run | Not a seed; kernel choice | No | No | No | n/a | Yes, by GPU model and CUDA/cuDNN version | Context7 + Observed (defaults) |
| CPU thread count | Whole run; not set in `src/` | Reduction order | No | No | No | n/a | Yes | Observed |
| OpenCV (IPP and SIMD dispatch) | `data/augmentations.py` via Albumentations | No RNG | n/a | n/a | n/a | n/a | Yes, by CPU family | Web search + Observed (build info) |
| albucore / SimSIMD kernels | Albumentations pixel math | No RNG | n/a | n/a | n/a | n/a | Likely, by CPU family | Unverified |
| Ultralytics `init_seeds` | Not called (repo bypasses `YOLO.train()`) | Would seed Python, NumPy, torch | n/a | n/a | n/a | n/a | n/a | Web search |

Preview tools (`tools/augmentation_preview_app.py:317`,
`tools/replay_probe/*`, `data/augmentations.py:217`) are seeded and do not
change data.

## Gaps after merging the seed branch

1. **Record the seed without MLflow.** `training/tracking.py:24` skips logging
   when no run is active.
2. **Define GPU determinism.** Add a config flag for
   `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark=False`,
   `cudnn.allow_tf32=False` and an explicit `CUBLAS_WORKSPACE_CONFIG`.
   Ultralytics sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` as an import side
   effect today (Observed).
3. **Record the hardware (decided: record, not pin). Done.** `log_hardware`
   tags each MLflow run with the device, GPU model, CPU instruction set,
   thread count, platform, and torch, CUDA and cuDNN versions. These change
   results even with a fixed seed.
4. **Pin the thread count.** Set `torch.set_num_threads` from config.
5. **Seed online augmentation per image.** torch seeds `random` and NumPy
   in each worker, but not Albumentations. Before any random op runs in a
   DataLoader, call `seed_augmentation_pipeline(pipeline, train.seed, epoch,
   path)` before each image. The result does not depend on workers or load
   order. The Dataset must receive the epoch.
6. **Restrict DataLoader `generator` overrides.** A Hydra loader with its own
   generator must take its seed from `${train.seed}`.
7. **Record the offline augment seed.** Write `name`, `seed` and `ops` into
   the manifest or DVC lineage, as the variant path does.
8. **Set the COCO subset options explicitly.** Pass `shuffle` and `seed` from
   config and record them.
9. **Seed or guard `FitImage`.** Give its Compose a seed, or reject random ops.
10. **Remove the dual OpenCV pin.** `uv.lock` holds `opencv-python 5.0.0.93`
    and `opencv-python-headless 4.13.0.92`. `import cv2` loads 5.0.0 here
    (Observed). Install order then decides the pixel results.
11. **Share one generator offline.** Switch `run_augment_stage` and
    `materialize_detection_variant` to `seed_augmentation_pipeline`. This
    changes the images of every Variant built with the same seed.
12. **Seed `GaussNoise` from NumPy.** Subclass it and `AdditiveNoise`, and
    override only `get_params_dependent_on_data` to build `noise_map` from
    `self.random_generator`. No constructor setting avoids `cv2.setRNGSeed`.

## Effects seeding cannot remove

- CUDA random values depend on the GPU's SM count, so dropout masks differ
  across GPU models.
- Deterministic flags give repeatable runs only on the same GPU model and
  software stack.
- OpenCV and SimSIMD pick CPU-specific kernels, so pixels differ across CPU
  families.
- `GaussNoise` and `AdditiveNoise` draw their OpenCV seed from 0 to 65,535.
  So one image shape and setting has at most 65,536 noise patterns.
  `cv2.setRNGSeed` also resets OpenCV's default RNG for later OpenCV calls
  (per thread in OpenCV 5.x, Context7; 4.13 Unverified).
