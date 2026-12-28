# Image fit: overview and contracts

## Overview

**Goal.** Detect what a model needs and what a Dataset holds. Then resize, pad, or crop to boxes, during training. The `training-run` agent picks which one.

| Slice | Delivers | Needs |
| --- | --- | --- |
| [A](2026-12-28-image-fit-slice-a.md) | Model size and channel needs | nothing |
| [B](2026-12-28-image-fit-slice-b.md) | Dataset size, channel, and box facts | nothing |
| [C](2026-12-28-image-fit-slice-c.md) | Resize, pad, and crop in the training loader | nothing |
| [D](2026-12-28-image-fit-slice-d.md) | Fit check, report command, agent guidance | A, B, C merged |
| [E](2026-12-28-image-fit-slice-e.md) | Records of every image change. **Sketch only.** | D, and the user's go-ahead |

- A, B, and C can be built in any order or in parallel.
- No slice changes a file region that another slice owns.
- Each slice plan stands alone, except for the contracts in this file.
- Each slice becomes one commit set. See the [orchestrator handoff](2026-12-28-image-fit-orchestrator-handoff.md) for order and gates.

**Not in any slice**

- Pixel normalization, non-square sizes, padding for segmentation masks, and saving resized Datasets.

**Rules for every slice**

- Read [project instructions][rules], [coding standards][coding], and [testing][testing] first.
- Tests use small 2D images and download nothing.
- Every image change must be recordable, as [slice E](2026-12-28-image-fit-slice-e.md) describes. Until E exists, add no random image step, and save no changed images.
- Copy each `feral-vision/conf/` change to `src/templates/conf/` when that file exists there.
- Finish with the pytest suite, without `as_needed` tests, and `ruff format --check`.
- Never run tests marked `as_needed`. They are for the user only, as [testing][testing] says.
- Start no training runs, on CPU or GPU. The user does that at the end. Tests are enough for this work.
- Test training code with a tiny model and one loss and backward step, on images of 32 px or less.
- Get a provider model through its adapter, from a tiny local architecture file. Do not set by hand what the adapter should set.
- Use the `mlflow_database_uri` fixture for an MLflow store, and pass `pip_requirements` when a test logs a model.
- Use official mocks, and prefer the tests that official libraries use, as [testing][testing] says. Real image operations on small images are allowed.
- Share costly setup in a session fixture, and give each test its own copy. Cache a composed config only when tests just read it.
- Run the suite in parallel with the command in [testing][testing].
- Add no new `ruff check` errors. `main` already had 148 at `041f61d`.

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
- C reads only `in_channels`, which exists today. So C does not wait for A.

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
def crop_window(boxes, image_size: tuple[int, int], margin: float) -> tuple[int, int, int, int]
class FitImage(v2.Transform):
    def __init__(self, size: int, fit: str = "resize", margin: float = 0.1): ...
```

- `resize` stretches the whole image to a square.
- `pad` scales the whole image until its long side fits, then centers it on a gray square. Animal shapes stay true.
- `pad` moves images and boxes only. It raises `ValueError` for masks, because a filled mask pixel would count as a class.
- The schema default is `resize`. The detection recipe sets `pad`.
- `boxes` is a non-empty `(N, 4)` array or tensor in pixel XYXY, as in contract 2.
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

### Contract 5: image change records (E provides; draft)

The draft is in the [slice E sketch](2026-12-28-image-fit-slice-e.md#draft-contract-5). Do not build against it yet.

### Shared-file ownership

| File | A | C | D |
| --- | --- | --- | --- |
| `config/schema.py` | `ArchitectureDetails` | `DataConfig` | none |
| `training/trainer.py` | none | built-in loader branch | one call at the top |
| `docs/agents/configuration.md` | `details` paragraph | new `data.fit` paragraph | link to the report |
| `docs/guide/training.rst` | none | resize, pad, and crop section | report command |

B shares no file with another slice except one line in `docs/api/data.rst`.

[rules]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/docs/agents/project_instructions.md
[coding]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/docs/agents/coding-standards.md
[testing]: ../agents/testing.md
