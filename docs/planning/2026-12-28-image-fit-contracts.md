# Image fit: overview and contracts

## Overview

**Goal.** Detect what a model needs and what a Dataset holds. Then resize, pad, or crop to boxes, during training. The `training-run` agent picks which one.

| Slice | Delivers | Needs |
| --- | --- | --- |
| [A](2026-12-28-image-fit-slice-a.md) | Model size and channel needs | nothing |
| [B](2026-12-28-image-fit-slice-b.md) | Dataset size, channel, and box facts, and image change records | nothing |
| [C](2026-12-28-image-fit-slice-c.md) | Resize, pad, and crop in the training loader | nothing |
| [D](2026-12-28-image-fit-slice-d.md) | Fit check, report command, agent guidance, and change records and seeds for training runs | part 1 (seeds): nothing; part 2: A, B, C merged |

- A, B, and C can be built in any order or in parallel.
- No slice changes a file region that another slice owns.
- Each slice plan stands alone, except for the contracts in this file.
- Each slice becomes one commit set. See the [orchestrator handoff](2026-12-28-image-fit-orchestrator-handoff.md) for order and gates.

**Not in any slice**

- Pixel normalization, non-square sizes, and saving resized Datasets.

**Rules for every slice**

- Read [project instructions][rules], [coding standards][coding], and [testing][testing] first.
- Tests use small 2D images and download nothing.
- Record every image change, as [contract 5](#contract-5-image-change-records-b-provides-d-uses) says. Until B is merged, add no random image step, and save no changed images.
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
- Add no new `ruff check` errors. `main` already had 112 at `0788e03`.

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

### Contract 2: Dataset facts (B provides; D uses)

```python
# sightkit_learn/data/image_facts.py
@dataclass(frozen=True)
class ImageRecord:
    path: Path            # relative to <root>/images
    height: int
    width: int
    channels: int         # as stored in the file
    boxes: np.ndarray     # (N, 4) float32, pixel XYXY; N is 0 without boxes

def read_image_records(root: str | Path) -> list[ImageRecord]: ...
def summarize_images(records: Sequence[ImageRecord]) -> dict[str, Any]: ...
```

- `root` holds `images/` and, optionally, `annotations/`.
- Records are sorted by `path`. The summary holds only JSON types.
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

### Contract 5: image change records (B provides; D uses)

Every change to an image is recorded. There are two kinds of record:

- **Program record:** how to repeat a change made by a deterministic program. One per Dataset or training run.
- **Edit record:** the exact edit, for any other change. One per changed file.

A program is deterministic only when all of these hold. If one fails or is unknown, use edit records.

- It is code in this repository or a pinned package, run with recorded settings and versions.
- Its input Dataset is identified by hash.
- Each random choice comes from `image_seed`, never from an image's position in a list. A step that repeats each epoch also uses the epoch number.
- A test shows that a second run in the same environment gives the same pixels.

```python
# sightkit_learn/data/image_changes.py
@dataclass(frozen=True)
class OriginRecord:
    dataset_id: str             # the Dataset before its first recorded edit

@dataclass(frozen=True)
class ProgramRecord:
    operation: str              # import path of the code that ran
    settings: dict[str, Any]
    packages: dict[str, str]    # name to version, for the packages that touch pixels
    code_sha256: str            # hash of the sightkit_learn source files
    code_commit: str | None     # None when the code is not in a Git checkout
    input_id: str | None        # Dataset ID; None when no manifest names the input
    output_id: str | None       # Dataset ID; None when the images are not saved

@dataclass(frozen=True)
class EditRecord:
    path: str                   # relative to the Dataset root: an image or annotation file
    input_sha256: str
    output_sha256: str
    original: str               # the kept original, under originals/
    steps: list[dict[str, Any]] # exact steps, when the editing tool exports them

def image_seed(seed: int, path: str) -> int: ...
def hash_files(root: str | Path) -> dict[str, str]: ...      # path to SHA-256
def dataset_id(files: Mapping[str, str]) -> str: ...
def program_record(operation: str, settings: Mapping[str, Any], *,
                   input_id: str | None, output_id: str | None = None) -> ProgramRecord: ...
def append_change(root: str | Path, change: OriginRecord | ProgramRecord | EditRecord) -> None: ...
def read_changes(root: str | Path) -> list[OriginRecord | ProgramRecord | EditRecord]: ...
def record_edit(root: str | Path, path: str, edited: str | Path,
                steps: Sequence[Mapping[str, Any]] = ()) -> EditRecord: ...
def check_changes(root: str | Path) -> bool: ...
```

- Records live in `<root>/image-changes.jsonl`, one JSON object per line with a `kind`. Lines are only added, never rewritten.
- The first line is an origin or a program record.
- `dataset_id` hashes the sorted lines of path and SHA-256. It and `hash_files` skip `image-changes.jsonl`, `originals/`, and `dataset-artifact.json`. A published manifest already lists every file's hash, so its ID needs no file reads.
- `image_seed` hashes the seed and the path, and returns an unsigned 32-bit number.
- The original and the edited file together are the exact edit. `steps` adds detail, but nothing depends on it.
- `check_changes` undoes the edits by hash, newest first. The result must equal the last program record's `output_id`, or the origin if there is none.
- `check_changes` raises `ValueError` that names the mismatch. It returns `True` when verified. Without records, it compares the files with `dataset-artifact.json`. Without that too, it returns `False`: unknown, not verified.
- Adding or removing files makes a new Dataset. It is not an image change.
- The publisher and the training VM already copy every file under the Dataset root, so records travel with the images.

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
- Augmentation keeps its own `augmentation.seed`, and stores it in the program record of contract 5.

### Shared-file ownership

| File | A | C | D |
| --- | --- | --- | --- |
| `config/schema.py` | `ArchitectureDetails` | `DataConfig` | `TrainConfig` |
| `training/trainer.py` | none | built-in loader branch | the check and the generator in `build_dataloader`, and one call each in `build_trainer` and `Trainer.fit` |
| `docs/agents/configuration.md` | `details` paragraph | new `data.fit` paragraph | link to the report, and `train.seed` |
| `docs/guide/training.rst` | none | resize, pad, and crop section | report command, and seed section |

B owns `data/augmentations.py`, `docs/agents/data.md`, and `docs/api/data.rst`. D owns `training/tracking.py`, `training/seeding.py`, `data/loading.py`, and `conf/train/*.yaml`. No other slice changes them.

[rules]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/agents/project_instructions.md
[coding]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/agents/coding-standards.md
[testing]: ../agents/testing.md
