"""Verify augmentation configs produce the promised image transformations."""

from __future__ import annotations

# stdlib
import shutil

# third-party
import cv2
import numpy as np
import pytest
from omegaconf import OmegaConf

# project
from sightkit_learn.data.augmentations import (
    AugmentationSweep,
    _instantiate_transform,
    derive_augmentation_seed,
    seed_augmentation_pipeline,
    build_augmentation_previews,
    materialize_detection_variant,
    run_augment_stage,
    write_augmentation_preview_html,
)
# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


def _pipeline(ops: list[dict[str, object]]):
    """Build a direct Albumentations pipeline from configured transform mappings."""
    import albumentations as A

    return A.Compose([_instantiate_transform(op) for op in ops])


@pytest.fixture(params=[(16, 24), (31, 17)], ids=["landscape", "portrait"])
def uint8_image(request: pytest.FixtureRequest) -> np.ndarray:
    """Provide a seeded RGB image in each supported orientation."""
    height, width = request.param
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Pipeline behavior
# ---------------------------------------------------------------------------


def test_direct_albumentations_pipeline_empty_config_preserves_input(
    uint8_image: np.ndarray,
) -> None:
    result = _pipeline([])(image=uint8_image)["image"]

    np.testing.assert_array_equal(result, uint8_image)


@pytest.mark.parametrize(
    ("transform_name", "axis"),
    [
        pytest.param("HorizontalFlip", 1, id="horizontal"),
        pytest.param("VerticalFlip", 0, id="vertical"),
    ],
)
def test_direct_albumentations_pipeline_applies_configured_flip(
    uint8_image: np.ndarray, transform_name: str, axis: int
) -> None:
    pipeline = _pipeline([{"name": transform_name, "p": 1.0}])

    result = pipeline(image=uint8_image)["image"]

    np.testing.assert_array_equal(result, np.flip(uint8_image, axis=axis))


@pytest.mark.parametrize(("height", "width"), [(1, 3), (3, 10), (10, 1)])
def test_direct_albumentations_pipeline_forwards_resize_dimensions(
    uint8_image: np.ndarray, height: int, width: int
) -> None:
    pipeline = _pipeline([{"name": "Resize", "height": height, "width": width}])

    result = pipeline(image=uint8_image)["image"]

    assert result.shape == (height, width, uint8_image.shape[-1])


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "message"),
    [
        pytest.param("CompletelyFakeTransform", "unknown transform", id="unknown"),
        pytest.param(
            "HorizontalFlipp",
            "unknown transform.*did you mean",
            id="near-typo",
        ),
    ],
)
def test_transform_construction_rejects_unknown_transform_names(
    name: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _pipeline([{"name": name}])


def test_build_augmentation_previews_returns_all_source_pages_as_grids(
    tmp_path,
) -> None:
    """Use this test to protect the local human-review preview contract."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    assert cv2.imwrite(str(source_dir / "one.png"), source_image)
    assert cv2.imwrite(str(source_dir / "two.png"), source_image + 1)

    previews = build_augmentation_previews(
        source_dir,
        [
            {"name": "HorizontalFlip", "p": 1.0},
            {"name": "VerticalFlip", "p": 1.0},
        ],
        [
            AugmentationSweep("HorizontalFlip", "p", (0.0, 1.0), is_binary=True),
            AugmentationSweep("VerticalFlip", "p", (0.0, 1.0), is_binary=True),
        ],
    )

    assert len(previews) == 2
    assert previews[0].source_path.name == "one.png"
    assert previews[0].row_sweep.transform == "HorizontalFlip"
    assert previews[0].column_sweep.transform == "VerticalFlip"
    assert [[variant.settings for variant in row] for row in previews[0].variants] == [
        [
            {"HorizontalFlip.p": 0.0, "VerticalFlip.p": 0.0},
            {"HorizontalFlip.p": 0.0, "VerticalFlip.p": 1.0},
        ],
        [
            {"HorizontalFlip.p": 1.0, "VerticalFlip.p": 0.0},
            {"HorizontalFlip.p": 1.0, "VerticalFlip.p": 1.0},
        ],
    ]
    np.testing.assert_array_equal(previews[0].variants[0][0].image, source_image)
    np.testing.assert_array_equal(
        previews[0].variants[-1][-1].image, np.flip(source_image, axis=(0, 1))
    )


def test_build_augmentation_previews_rejects_duplicate_sweeps(tmp_path) -> None:
    """Use this test to preserve distinct preview dimensions for every sweep."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    assert cv2.imwrite(str(source_dir / "one.png"), np.zeros((3, 4, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="duplicate sweep HorizontalFlip.p"):
        build_augmentation_previews(
            source_dir,
            [{"name": "HorizontalFlip", "p": 1.0}],
            [
                AugmentationSweep("HorizontalFlip", "p", (0.0, 1.0), is_binary=True),
                AugmentationSweep("HorizontalFlip", "p", (0.0, 1.0), is_binary=True),
            ],
        )


def test_build_augmentation_previews_requires_three_non_binary_values(tmp_path) -> None:
    """Use this test to preserve enough variation for human augmentation review."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    assert cv2.imwrite(str(source_dir / "one.png"), np.zeros((3, 4, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="Rotate.limit requires at least three values"):
        build_augmentation_previews(
            source_dir,
            [
                {"name": "Rotate", "limit": 0, "p": 1.0},
                {"name": "VerticalFlip", "p": 1.0},
            ],
            [
                AugmentationSweep("Rotate", "limit", (-10, 10)),
                AugmentationSweep("VerticalFlip", "p", (0.0, 1.0), is_binary=True),
            ],
        )


def test_write_augmentation_preview_html_creates_structured_grid_assets(
    tmp_path,
) -> None:
    """Use this test to protect the interactive local augmentation-viewer contract."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    assert cv2.imwrite(str(source_dir / "one.png"), source_image)
    previews = build_augmentation_previews(
        source_dir,
        [
            {"name": "HorizontalFlip", "p": 1.0},
            {"name": "VerticalFlip", "p": 1.0},
        ],
        [
            AugmentationSweep(
                "HorizontalFlip",
                "p",
                (0.0, 0.5, 1.0),
                display_values=("off", "partial", "full"),
            ),
            AugmentationSweep("VerticalFlip", "p", (0.0, 0.5, 1.0)),
        ],
    )

    index = write_augmentation_preview_html(previews, tmp_path / "aug_preview")

    document = index.read_text(encoding="utf-8")
    assert index.name == "index.html"
    assert 'type="range"' in document
    assert 'data-action="decrease"' in document
    assert 'class="workspace"' in document
    assert 'class="controls"' in document
    assert "grid-template-columns: repeat(2, minmax(19rem, 1fr))" in document
    assert 'class="slider-pair"' in document
    assert 'class="slider-row"' in document
    assert "pointer-events: none" not in document
    assert 'className: "original-badge", textContent: "Original source"' in document
    assert (
        "image.src = isOriginal ? page.sourceAsset : page.variants[row][column]"
        in document
    )
    assert "object-fit: contain" in document
    assert '"displayValues": ["off", "partial", "full"]' in document
    assert len(tuple(index.parent.glob("assets/page-1/*.png"))) == 10
    rendered_source = cv2.imread(str(index.parent / "assets/page-1/source.png"))
    np.testing.assert_array_equal(rendered_source, source_image)


# ---------------------------------------------------------------------------
# Materialized detection variants
# ---------------------------------------------------------------------------


@pytest.fixture
def detection_source(tmp_path):
    """Write a one-image detection Dataset with the given YOLO rows."""
    source = tmp_path / "raw"
    (source / "images").mkdir(parents=True)
    (source / "annotations").mkdir()
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    assert cv2.imwrite(str(source / "images" / "animal.jpg"), image)

    def write(rows: str):
        (source / "annotations" / "animal.txt").write_text(rows)
        return source

    return write


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param("3 0.25 0.5 0.2 0.4\n", [0.75, 0.5, 0.2, 0.4], id="inside"),
        pytest.param(
            "3 0.100000 0.5 0.200001 0.4\n\n", [0.9, 0.5, 0.2, 0.4], id="rounded-edge"
        ),
    ],
)
def test_materialize_detection_variant_cotransforms_yolo_boxes_without_duplication(
    detection_source, tmp_path, rows, expected
) -> None:
    """One source image produces one flipped image with its class-labelled box transformed."""
    source = detection_source(rows)

    destination = materialize_detection_variant(
        source,
        tmp_path / "augmented",
        [{"name": "HorizontalFlip", "p": 1.0}],
        seed=7,
    )

    assert sorted(path.name for path in (destination / "images").iterdir()) == [
        "animal.jpg"
    ]
    class_id, *box = (destination / "annotations" / "animal.txt").read_text().split()
    assert class_id == "3"
    np.testing.assert_allclose([float(value) for value in box], expected, rtol=1e-5)


@pytest.mark.parametrize("row", ["3 0.1 0.5 0.3 0.4", "3 0.5 0.5 0 0.4"])
def test_materialize_detection_variant_rejects_an_invalid_box(
    detection_source, tmp_path, row
) -> None:
    """A box past the image edge or without a size stops the step."""
    with pytest.raises(ValueError, match="animal.txt: box 1"):
        materialize_detection_variant(
            detection_source(f"{row}\n"), tmp_path / "augmented", [], seed=7
        )


# ---------------------------------------------------------------------------
# Repeatable augmentation
# ---------------------------------------------------------------------------

_RANDOM_OPS = [
    {"name": "HorizontalFlip", "p": 0.5},
    {"name": "RandomBrightnessContrast", "p": 1.0},
    {"name": "GaussNoise", "p": 1.0},
]


def _save_image(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.random.default_rng(value).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _add_labeled_image(root, name, value):
    _save_image(root / "images" / f"{name}.png", value)
    (root / "annotations").mkdir(exist_ok=True)
    (root / "annotations" / f"{name}.txt").write_text("0 0.5 0.5 0.4 0.4\n")


def _materialize(source, destination):
    materialize_detection_variant(source, destination, _RANDOM_OPS, seed=7)


def _augment(source, destination):
    """Run the stage on ``source/images`` and move its output to ``destination``."""
    work = destination.with_name(f"{destination.name}-work")
    shutil.copytree(source / "images", work / "raw")
    cfg = OmegaConf.create(
        {
            "data": {"root": str(work)},
            "augmentation": {"name": "random", "seed": 7, "ops": _RANDOM_OPS},
        }
    )
    run_augment_stage(cfg)
    (work / "augmented").rename(destination)


@pytest.mark.parametrize("augment", [_materialize, _augment])
def test_saved_augmentation_repeats_and_ignores_added_images(tmp_path, augment):
    """Equal inputs give equal files, and a new image leaves the others unchanged."""
    source = tmp_path / "source"
    for value, name in enumerate(["b", "d"]):
        _add_labeled_image(source, name, value)
    augment(source, tmp_path / "first")
    augment(source, tmp_path / "second")
    _add_labeled_image(source, "a", 5)
    augment(source, tmp_path / "more")

    first, second, more = (
        {
            path.relative_to(tmp_path / name): path.read_bytes()
            for path in (tmp_path / name).rglob("*.*")
        }
        for name in ("first", "second", "more")
    )
    assert first == second
    assert first.items() < more.items()


def test_augmentation_seed_keeps_published_variant_seeds():
    """A path gives the seed that published Variants used, on every OS."""
    from pathlib import Path, PureWindowsPath

    assert derive_augmentation_seed(7, Path("sub/a.jpg")) == 1635222826
    assert derive_augmentation_seed(7, PureWindowsPath("sub\\a.jpg")) == 1635222826


def test_augmentation_seed_changes_each_epoch_and_repeats(uint8_image):
    """The same epoch repeats an augmentation; the next epoch changes it."""
    pipeline = _pipeline(_RANDOM_OPS)

    def augment(epoch: int) -> np.ndarray:
        image_seed = seed_augmentation_pipeline(pipeline, 7, epoch, "a.jpg")
        assert image_seed == derive_augmentation_seed(7, epoch, "a.jpg")
        return pipeline(image=uint8_image)["image"]

    assert np.array_equal(augment(0), augment(0))
    assert not np.array_equal(augment(0), augment(1))


def test_seeded_pipeline_transforms_draw_independently(uint8_image):
    """Two p=0.5 flips do not always apply together."""
    import albumentations as A

    flips = A.Compose(
        [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)], save_applied_params=True
    )
    counts = set()
    for name in range(50):
        seed_augmentation_pipeline(flips, 7, str(name))
        counts.add(len(flips(image=uint8_image)["applied_transforms"]))
    assert 1 in counts
