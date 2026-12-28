# Image fit, slice E: Record image changes (sketch only)

**Do not build this yet.** This file sketches how the work would fit the plan. Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## The rule

Every change to an image is recorded. There are two kinds of record:

| The change was made by | Record | Size |
| --- | --- | --- |
| A deterministic program | **Program record:** how to repeat the change | One per Dataset or training run |
| Anything else, such as a manual edit, an unseeded random step, or a tool that cannot repeat its result | **Edit record:** the exact edit | One per changed image |

A program counts as deterministic only when all of these hold:

- It is committed code, run with recorded settings and package versions.
- Its input images and annotations are identified by SHA-256.
- Each random choice comes from a recorded seed and the image's path, not its position in a list. Steps that repeat each epoch also use the epoch number.
- A second run in the same environment gives the same pixels. A test proves this.

If any point fails or is unknown, use an edit record.

## What changes images today

| Step | Kind | Gap |
| --- | --- | --- |
| [`FitImage`][e-fit] and gray or RGB reading, while training loads images | Deterministic. Repeat calls gave equal pixels. | The run already logs its settings and the manifest hash. Package versions, the code commit, and the channel mode used are not logged by project code. |
| [`materialize_detection_variant`][e-variant] | Seeded, but by list position | Adding one image changes the edits of every later image. No record is written. |
| [`run_augment_stage`][e-stage] | **Not deterministic:** it ignores `augmentation.seed` | Two runs give different images. No record is written. |
| Manual edits | Not deterministic | Nothing records them. |

## Draft contract 5

Names may change until the user approves this slice.

```python
# sightkit_learn/data/image_changes.py
@dataclass(frozen=True)
class ProgramRecord:
    operation: str              # import path of the code that ran
    settings: dict[str, Any]    # for example fit, image_size, crop_margin, seed
    code_commit: str
    packages: dict[str, str]    # for example torchvision, opencv, albumentations
    input_sha256: str           # the input Dataset's manifest

@dataclass(frozen=True)
class EditRecord:
    path: str                   # relative to <root>/images
    input_sha256: str
    output_sha256: str
    edits: list[dict[str, Any]] # ordered steps with exact values
    original: str | None        # kept original, when the steps cannot be repeated
```

- **Exact** means that the input plus the record gives the output, pixel for pixel. The output hash proves it.
- If a tool cannot export repeatable steps, keep both the original and the edited file. The two files are then the exact record.
- An edit that moves pixels also records the matching annotation change.
- A later change adds a record. It never rewrites an earlier one.

## Where records live

- **Changes while training loads images:** in the MLflow run, next to `run_config/` and `data_lineage/`. The calls sit beside [`log_resolved_config`][e-config] and [`log_dataset_lineage`][e-lineage].
- **Changes saved as a Dataset Variant:** in the Dataset, listed in `dataset-artifact.json`. The record is then hashed and published with the images. The publisher must learn to include it.

## Fit with the other slices

| Slice | Effect |
| --- | --- |
| A, B | None. They only read. |
| C (built) | None. `FitImage` has no random choices, so it needs one program record per run. |
| D | None now. Slice E would later make the fit check reject a change that has no record. |

Slice E would start after D, and finish before the user's training run, so that run is recorded.

## Likely work

1. Add contract 5, plus reading and writing records as JSON.
2. Log a program record for `data.fit` in each training run.
3. Seed both augmentation functions from the seed and image path, and write a program record.
4. Add a command that records a manual edit from its original and edited files.
5. Add a check that every changed image has a record, and that its hashes match.

## Checks

- Two runs of each program give equal hashes. Adding an image leaves the others unchanged.
- An edit record rebuilds its image exactly. A changed file fails the check.
- A random step without a seed cannot get a program record.

## Known facts

- Albumentations 2.0.8 repeats an edit exactly with a fixed seed. `ReplayCompose` also repeats it from saved values. Both were tested on one small image.
- `ReplayCompose` output can hold NumPy arrays, so plain `json.dumps` fails on it.
- The same program can round pixels differently on another processor or OpenCV version, as the [replay test][e-replay] measured. A program record therefore names its environment.
- The [2026-12-12 design][e-design] already describes seeds, hashes, and build records for Dataset Variants. Slice E would be its first small step, not a second system. That design does not cover manual edits.

[e-fit]: 2026-12-28-image-fit-slice-c.md
[e-variant]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/data/augmentations.py#L560
[e-stage]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/data/augmentations.py#L516
[e-config]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/training/tracking.py#L19
[e-lineage]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/training/tracking.py#L68
[e-replay]: ../external_refs/2026-12-12-replay-sensitivity-results.md
[e-design]: ../external_refs/2026-12-12-data-versioning-augmentation-eval.md
