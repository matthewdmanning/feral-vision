# Image fit: overview and contracts

## Overview

**Goal.** Detect what a model needs and what a Dataset holds. Then resize, pad, or crop to boxes, during training. The `training-run` agent picks which one.

**Scope.** These changes only conform data to the requirements of a model, for training or inference. They are steps of those workflows, not a standalone module. They do not version, edit, or curate Datasets.

| Slice | Delivers | Needs |
| --- | --- | --- |
| [A](2026-12-28-image-fit-slice-a.md) | Model size and channel needs | nothing |
| [B](2026-12-28-image-fit-slice-b.md) | Image size, channel, and box measurements, and repeatable augmentation | nothing |
| [C](2026-12-28-image-fit-slice-c.md) | Resize, pad, and crop in the training loader | nothing |
| [D](2026-12-28-image-fit-slice-d.md) | Fit check, report command, agent guidance, and seeds for training runs | part 1 (seeds): nothing; part 2: A, B, C merged |

- A, B, and C can be built in any order or in parallel.
- No slice changes a file region that another slice owns.
- Each slice plan stands alone, except for the contracts in this file.
- Each slice becomes one commit set. See the [orchestrator handoff](2026-12-28-image-fit-orchestrator-handoff.md) for order and gates.

**Not in any slice**

- Pixel normalization, non-square sizes, and saving resized Datasets.

**Rules for every slice**

- Read [project instructions][rules], [coding standards][coding], and [testing][testing] first.
- Tests use small 2D images and download nothing.
- Change images and labels only through operations in the Hydra config. Use the existing versioning, as [contract 5](#contract-5-recorded-changes-existing-tools) says. Do not edit them by hand, and add no new versioning code.
- Set and record every random seed, as the [project rule](../agents/project_instructions.md#random-seeds) says. This includes test data.
- Copy each `feral-vision/conf/` change to `src/templates/conf/` when that file exists there.
- Run only the test files that cover your change, plus `mypy src` and `ruff format --check`. The full suite runs only in GitHub checks; agents must not run it.
- Never run tests marked `as_needed`. They are for the user only, as [testing][testing] says.
- Start no training runs, on CPU or GPU. The user does that at the end. Tests are enough for this work.
- For models, test only the type, size, and dimensions of the input and output, with a mock of the real model class. Do not test loss values or gradients. See the [model testing strategy](2026-12-28-model-testing-strategy.md).
- Extend an existing test before adding one. Remove a test that a contract test already covers.
- Use the `mlflow_database_uri` fixture for an MLflow store, and pass `pip_requirements` when a test logs a model.
- Use official mocks, and prefer the tests that official libraries use, as [testing][testing] says. Real image operations on small images are allowed.
- Share costly setup in a session fixture, and give each test its own copy. Cache a composed config only when tests just read it.
- Add no new `ruff check` errors. `main` has 105 at `97210ac`.

## Contracts between slices

A slice may change its internals. Changing a contract needs an update here first.

### Contract 1: model requirements (A provides; C and D use)

```python
# sightkit_learn/config/schema.py, ArchitectureDetails
in_channels: Optional[int]           # exists
input_size: Optional[list[int]]      # exists, [height, width]
min_input_size: Optional[list[int]]  # exists, [height, width]
size_divisor: Optional[int] = None           # new: each side must be a multiple
fixed_input_size: Optional[bool] = None      # new: only input_size is accepted

# sightkit_learn/models/architecture.py
def check_image_size(details: Any, image_size: int) -> None: ...
```

- `None` always means unknown, never "no limit". `details` itself can be `None`.
- `check_image_size` raises `ValueError` naming the broken rule. It ignores unknown fields.
- `in_channels` is required, by #120. Every model config sets it, and `config.requirements.required_image_channels(cfg)` raises when it is missing, or when the built-in loader cannot read it. The other fields stay optional.
- C reads only `in_channels`. So C does not wait for A.

### Contract 2: image measurements (B provides; D uses)

```python
# sightkit_learn/data/image_measurements.py
@dataclass(frozen=True)
class ImageMeasurement:
    path: Path            # relative to <root>/images
    height: int
    width: int
    channels: int         # as stored in the file
    boxes: np.ndarray     # (N, 4) float32, pixel XYXY; N is 0 without boxes

def read_image_measurements(root: str | Path) -> list[ImageMeasurement]: ...
def summarize_image_measurements(measurements: Sequence[ImageMeasurement]) -> dict[str, Any]: ...
```

- `root` holds `images/` and, optionally, `annotations/`.
- Measurements are sorted by `path`. YOLO boxes come from `annotations/<image name>.txt`, as in the training loader. The summary holds only JSON types.
- B knows nothing about models or Hydra.

### Contract 3: fit settings and geometry (C provides; D uses)

```python
# sightkit_learn/config/schema.py, DataConfig
fit: ImageFit = ImageFit.resize      # str enum: "resize" | "pad" | "crop_to_box"
crop_margin: float = 0.1             # border on each side, as a fraction of box size

# sightkit_learn/data/transforms.py
MASK_FILL = 255
def crop_window(boxes, image_size: tuple[int, int], margin: float) -> tuple[int, int, int, int]: ...
class FitImage:
    def __init__(self, size: int, fit: str = "resize", margin: float = 0.1, scale: bool = False): ...
    def __call__(self, image, annotations: list[Annotation] | None = None): ...
```

- `resize` stretches the whole image to a square.
- `pad` scales the whole image until its long side fits, then centers it on a gray square. Animal shapes stay true.
- `FitImage` runs Albumentations (#120) and has no random choices. It takes the image and its annotations, and returns both.
- With `pad`, border pixels of a mask are `MASK_FILL`. The loss must ignore that value.
- A box without a size or past the image edge raises `ValueError`. `BBoxAnnotation.load` checks this too, so slice B's reader also stops on such a file.
- The schema default is `resize`. The detection recipe sets `pad`.
- `boxes` is a non-empty `(N, 4)` array in pixel XYXY, as in contract 2.
- `image_size` is `(height, width)`. The result is `(top, left, height, width)`.
- The window holds every box in full and stays inside the image.
- Task rule: `crop_to_box` gives one sample per box for classification. Other tasks get one window around all boxes.

### Contract 4: the fit check (D provides; training uses)

```python
# sightkit_learn/data/image_fit.py
def check_image_fit(cfg: Any) -> None: ...
```

- It needs only the composed config, not the Dataset. It raises `ValueError`.
- D adds the single call at the top of `build_dataloader`. C does not call it.

### Contract 5: recorded changes (existing tools)

No slice adds versioning code. These tools already record every change:

| Record | Holds |
| --- | --- |
| Hydra config | The operations, their settings, and the seed. `log_resolved_config` stores it with each MLflow run, `data.fit` included |
| DVC | The version of each Dataset |
| `dataset-artifact.json` | The SHA-256 of every published file. `log_dataset_lineage` stores it with each MLflow run |

- Augmentation may change images when its operations are in the Hydra config.
- `run_augment_stage` and `materialize_detection_variant` seed each image from the configured seed and the image's path. The same config and Dataset give the same images.
- `materialize_detection_variant.sh` publishes an augmented Dataset with `publish_dataset_artifact` (#131).
- Seed each image with `seed_augmentation_pipeline` (#128). `Compose(seed)` alone gives every transform the same draws.

### Contract 6: training seed (D provides; training uses)

```python
# sightkit_learn/config/schema.py, TrainConfig
seed: int = 0

# sightkit_learn/training/seeding.py
def seed_everything(seed: int) -> None: ...          # Python, NumPy, and PyTorch
def loader_generator(seed: int) -> torch.Generator: ...
```

- `train.seed` is the only seed of a training run. `null` is rejected, because the field is not optional.
- `build_trainer` calls `seed_everything` before it builds the model, so new weights repeat.
- `build_dataloader` gives every training loader its own `loader_generator`. The image order then does not depend on how many random numbers the model uses.
- `log_resolved_config` already stores the whole config in the MLflow run, so it records the seed. Add no second copy.
- Augmentation keeps its own `augmentation.seed` in the same config.

### Shared-file ownership

| File | A | C | D |
| --- | --- | --- | --- |
| `config/schema.py` | `ArchitectureDetails` | `DataConfig` | `TrainConfig` |
| `training/trainer.py` | none | built-in loader branch | the check and the generator in `build_dataloader`, and one call in `build_trainer` |
| `docs/agents/configuration.md` | `details` paragraph | new `data.fit` paragraph | link to the report, and `train.seed` |
| `docs/guide/training.rst` | none | resize, pad, and crop section | report command, and seed section |

B owns `data/augmentations.py`, `docs/agents/data.md`, and `docs/api/data.rst`. D owns `training/seeding.py`, `data/loading.py`, and `conf/train/*.yaml`. No other slice changes them.

[rules]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/agents/project_instructions.md
[coding]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/agents/coding-standards.md
[testing]: ../agents/testing.md
