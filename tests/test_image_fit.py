"""Contracts for fitting images, boxes, and masks to one training size."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf
from torch import nn
from torchvision import tv_tensors
from torchvision.io import ImageReadMode

from sightkit_learn.config.schema import (
    ArchitectureDetails,
    DataConfig,
    ImageFit,
    ModelConfig,
    SourceConfig,
    TrainConfig,
)
from sightkit_learn.config.store import register_configs
from sightkit_learn.data.annotations import (
    BBoxAnnotation,
    DetectionAnnotation,
    MaskAnnotation,
)
from sightkit_learn.data.dataset import (
    AnnotationDataset,
    BoxCropDataset,
    StreamingAnnotationDataset,
)
from sightkit_learn.data.transforms import AnnotationTransform, FitImage, crop_window
from sightkit_learn.io_utils import DatasetSource
from sightkit_learn.training.execution import prediction_loss
from sightkit_learn.training.trainer import build_dataloader

_REPOSITORY = Path(__file__).resolve().parents[1]
_CONF_ROOTS = [
    _REPOSITORY / "feral-vision" / "conf",
    _REPOSITORY / "src" / "templates" / "conf",
]


def _boxes(rows, image_size):
    """Build pixel XYXY boxes for one image."""
    return tv_tensors.BoundingBoxes(
        torch.tensor(rows, dtype=torch.float32).reshape(-1, 4),
        format="XYXY",
        canvas_size=image_size,
    )


@pytest.fixture
def yolo_root(tmp_path):
    """Write images of mixed sizes and channels with normalized YOLO boxes."""
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    samples = {
        "a_wide_rgb": ((40, 80, 3), "0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n"),
        "b_tall_gray": ((60, 30), "1 0.5 0.5 0.5 0.5\n"),
        "c_square_rgba": ((50, 50, 4), "0 0.1 0.1 0.2 0.2\n"),
        "d_empty_rgb": ((20, 70, 3), ""),
    }
    for stem, (shape, rows) in samples.items():
        image = np.full(shape, 200, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "images" / f"{stem}.png"), image)
        (tmp_path / "annotations" / f"{stem}.txt").write_text(rows)
    return tmp_path


@pytest.fixture
def loader_config(yolo_root):
    """Build the structured settings read by the built-in loader."""

    def build(fit="resize", task="detection", in_channels=3, details=True):
        source = "ultralytics" if task == "detection" else "local"
        model = ModelConfig(
            architecture=SourceConfig(source=source, id="test", location="unused"),
            details=ArchitectureDetails(in_channels=in_channels) if details else None,
        )
        return OmegaConf.create(
            {
                "data": OmegaConf.structured(
                    DataConfig(root=str(yolo_root), image_size=32, fit=ImageFit(fit))
                ),
                "model": OmegaConf.structured(model),
                "train": OmegaConf.structured(
                    TrainConfig(batch_size=4, task=task, num_classes=2)
                ),
            }
        )

    return build


# --- crop_window ------------------------------------------------------------


@pytest.mark.parametrize(
    ("boxes", "image_size", "margin", "expected"),
    [
        pytest.param([[30, 40, 50, 60]], (100, 100), 0.0, (40, 30, 20, 20), id="exact"),
        pytest.param(
            [[30, 40, 50, 60]], (100, 100), 0.1, (38, 28, 24, 24), id="margin"
        ),
        pytest.param([[30, 40, 70, 60]], (100, 100), 0.0, (30, 30, 40, 40), id="grown"),
        pytest.param([[0, 0, 10, 20]], (100, 100), 0.1, (0, 0, 24, 24), id="edge"),
        pytest.param(
            [[90, 80, 100, 100]], (100, 100), 0.1, (76, 76, 24, 24), id="far-edge"
        ),
        pytest.param(
            [[10, 10, 20, 20], [40, 30, 50, 50]],
            (100, 100),
            0.0,
            (10, 10, 40, 40),
            id="several",
        ),
        pytest.param(
            [[10, 5, 90, 15]], (20, 100), 0.0, (0, 10, 20, 80), id="wider-than-tall"
        ),
    ],
)
def test_crop_window_position(boxes, image_size, margin, expected):
    window = crop_window(np.array(boxes, dtype=np.float32), image_size, margin)

    assert window == expected
    assert crop_window(torch.tensor(boxes), image_size, margin) == expected


def test_crop_window_holds_every_box_inside_the_image():
    generator = np.random.default_rng(0)
    for _ in range(200):
        height, width = generator.integers(5, 80, size=2)
        corners = generator.uniform(0, [width, height], size=(3, 2, 2))
        boxes = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)

        top, left, crop_height, crop_width = crop_window(
            boxes, (height, width), float(generator.uniform(0, 0.5))
        )

        assert 0 <= top <= boxes[:, 1].min()
        assert 0 <= left <= boxes[:, 0].min()
        assert boxes[:, 3].max() <= top + crop_height <= height
        assert boxes[:, 2].max() <= left + crop_width <= width


# --- FitImage ---------------------------------------------------------------


def test_resize_stretches_image_and_boxes():
    image = tv_tensors.Image(torch.zeros(3, 40, 80, dtype=torch.uint8))

    fitted, boxes = FitImage(20)(image, _boxes([[8, 4, 40, 20]], (40, 80)))

    assert fitted.shape == (3, 20, 20)
    assert boxes.canvas_size == (20, 20)
    torch.testing.assert_close(
        boxes.as_subclass(torch.Tensor), torch.tensor([[2.0, 2.0, 10.0, 10.0]])
    )


def test_crop_to_box_moves_image_boxes_and_mask_together():
    image = torch.zeros(1, 40, 60, dtype=torch.uint8)
    image[:, 10:20, 30:40] = 255
    mask = torch.zeros(40, 60, dtype=torch.uint8)
    mask[10:20, 30:40] = 7
    labels = torch.tensor([3])

    fitted, boxes, moved, kept = FitImage(20, "crop_to_box", margin=0.0)(
        tv_tensors.Image(image),
        _boxes([[30, 10, 40, 20]], (40, 60)),
        tv_tensors.Mask(mask),
        labels,
    )

    assert (fitted == 255).all()
    assert (moved == 7).all()
    assert moved.shape == (20, 20)
    torch.testing.assert_close(
        boxes.as_subclass(torch.Tensor), torch.tensor([[0.0, 0.0, 20.0, 20.0]])
    )
    torch.testing.assert_close(kept, labels)


@pytest.mark.parametrize("fit", ["resize", "crop_to_box"])
def test_mask_keeps_its_class_values(fit):
    mask = torch.randint(0, 5, (33, 47), dtype=torch.uint8) * 50

    _, moved, _ = FitImage(20, fit)(
        tv_tensors.Image(torch.zeros(3, 33, 47, dtype=torch.uint8)),
        tv_tensors.Mask(mask),
        _boxes([[5, 5, 30, 25]], (33, 47)),
    )

    assert set(moved.unique().tolist()) <= {0, 50, 100, 150, 200}


def test_crop_to_box_without_boxes_resizes_the_whole_image():
    image = tv_tensors.Image(torch.randint(0, 256, (3, 30, 50), dtype=torch.uint8))
    empty = _boxes([], (30, 50))

    cropped, boxes = FitImage(16, "crop_to_box")(image, empty)

    torch.testing.assert_close(cropped, FitImage(16)(image))
    assert boxes.shape == (0, 4)


@pytest.mark.parametrize(
    ("image_size", "content", "expected_box"),
    [
        pytest.param(
            (20, 40), (slice(10, 30), slice(0, 40)), [0, 10, 40, 30], id="wide"
        ),
        pytest.param(
            (40, 20), (slice(0, 40), slice(10, 30)), [10, 0, 30, 40], id="tall"
        ),
        pytest.param(
            (10, 20), (slice(10, 30), slice(0, 40)), [0, 10, 40, 30], id="enlarged"
        ),
    ],
)
def test_pad_keeps_shape_and_centers_on_gray(image_size, content, expected_box):
    height, width = image_size
    image = tv_tensors.Image(torch.full((3, height, width), 200, dtype=torch.uint8))

    fitted, boxes = FitImage(40, "pad")(
        image, _boxes([[0, 0, width, height]], image_size)
    )

    expected = torch.full((3, 40, 40), 114, dtype=torch.uint8)
    expected[(slice(None), *content)] = 200
    torch.testing.assert_close(fitted.as_subclass(torch.Tensor), expected)
    torch.testing.assert_close(
        boxes.as_subclass(torch.Tensor), torch.tensor([expected_box]).float()
    )


@pytest.mark.parametrize(
    ("dtype", "gray"),
    [(torch.uint8, 114), (torch.uint16, 29298), (torch.float32, 114 / 255)],
)
def test_pad_gray_follows_the_image_range(dtype, gray):
    image = tv_tensors.Image(torch.zeros(1, 10, 20, dtype=dtype))

    fitted = FitImage(20, "pad")(image)

    assert fitted.dtype == dtype
    assert fitted[0, 0, 0].item() == pytest.approx(gray)
    assert fitted[0, 10, 10].item() == 0


def test_pad_rejects_masks():
    image = tv_tensors.Image(torch.zeros(3, 10, 20, dtype=torch.uint8))
    mask = tv_tensors.Mask(torch.zeros(10, 20, dtype=torch.uint8))

    with pytest.raises(ValueError, match="does not support masks"):
        FitImage(16, "pad")(image, mask)


# --- Datasets ---------------------------------------------------------------


@pytest.mark.parametrize(
    "dataset_class", [AnnotationDataset, StreamingAnnotationDataset]
)
def test_datasets_return_normalized_boxes_after_the_joint_transform(
    yolo_root, dataset_class
):
    dataset = dataset_class(
        DatasetSource(yolo_root),
        transforms=AnnotationTransform(FitImage(80, "pad")),
    )

    image, [annotation] = next(iter(dataset))

    assert type(image) is torch.Tensor
    assert image.shape == (3, 80, 80)
    np.testing.assert_allclose(
        annotation.boxes, [[0.25, 0.5, 0.25, 0.25], [0.75, 0.5, 0.25, 0.25]]
    )
    assert annotation.class_ids.tolist() == [0, 1]


def test_annotation_transform_keeps_inputs_and_other_annotations():
    boxes = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    mask = np.zeros((20, 40), dtype=np.uint8)
    mask[5:15, 10:30] = 3
    annotations = [
        BBoxAnnotation(Path("a.txt"), boxes.copy(), np.array([1])),
        MaskAnnotation(Path("a.png"), mask.copy()),
        DetectionAnnotation(present=True),
    ]

    _, moved = AnnotationTransform(FitImage(20, "crop_to_box", margin=0.0))(
        torch.zeros(3, 20, 40, dtype=torch.uint8), annotations
    )

    # The window grows from 20x10 to 20x20, so the box fills half its height.
    np.testing.assert_allclose(moved[0].boxes, [[0.5, 0.5, 1.0, 0.5]])
    assert moved[1].mask.shape == (20, 20)
    assert (moved[1].mask[5:15] == 3).all()
    assert moved[2] is annotations[2]
    np.testing.assert_array_equal(annotations[0].boxes, boxes)
    np.testing.assert_array_equal(annotations[1].mask, mask)


@pytest.mark.parametrize(
    ("mode", "channels"),
    [(ImageReadMode.GRAY, 1), (ImageReadMode.RGB, 3)],
)
def test_source_mode_sets_channels_and_survives_partition(yolo_root, mode, channels):
    source = DatasetSource(yolo_root, mode=mode)

    for view in (source, source.partition(1, 2)):
        assert {view.load(i)[0].shape[0] for i in range(len(view))} == {channels}


def test_source_loads_annotations_without_the_image(yolo_root):
    source = DatasetSource(yolo_root)
    (yolo_root / "images" / "a_wide_rgb.png").unlink()

    [annotation] = source.load_annotations(0)

    assert annotation.class_ids.tolist() == [0, 1]


def test_box_crop_dataset_has_one_labeled_sample_per_box(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    image = np.zeros((40, 80, 3), dtype=np.uint8)
    image[10:30, 10:30] = 50
    image[10:30, 50:70] = 150
    cv2.imwrite(str(tmp_path / "images" / "pair.png"), image)
    (tmp_path / "annotations" / "pair.txt").write_text(
        "4 0.25 0.5 0.25 0.5\n2 0.75 0.5 0.25 0.5\n"
    )

    dataset = BoxCropDataset(
        DatasetSource(tmp_path), FitImage(16, "crop_to_box", margin=0.0)
    )

    samples = [dataset[index] for index in range(len(dataset))]
    assert [class_id for _, class_id in samples] == [4, 2]
    assert [crop.unique().tolist() for crop, _ in samples] == [[50], [150]]
    assert all(crop.shape == (3, 16, 16) for crop, _ in samples)


# --- Built-in loader --------------------------------------------------------


@pytest.mark.parametrize("fit", ["resize", "pad", "crop_to_box"])
@pytest.mark.parametrize("in_channels", [1, 3])
def test_mixed_images_form_one_detection_batch(loader_config, fit, in_channels):
    [batch] = build_dataloader(loader_config(fit, in_channels=in_channels))

    assert batch.images.shape == (4, in_channels, 32, 32)
    assert batch.images.dtype == torch.uint8
    assert batch.boxes.shape == (4, 4)
    assert ((batch.boxes >= 0) & (batch.boxes <= 1)).all()


@pytest.mark.parametrize("details", [True, False])
def test_unknown_channels_are_left_unchanged(loader_config, details):
    cfg = loader_config(in_channels=None, details=details)
    cfg.train.batch_size = 1

    channels = sorted(batch.images.shape[1] for batch in build_dataloader(cfg))

    assert channels == [1, 3, 3, 4]


def test_classification_crops_form_labeled_batches(loader_config):
    [(images, labels)] = build_dataloader(
        loader_config("crop_to_box", task="classification")
    )

    assert images.shape == (4, 3, 32, 32)
    assert sorted(labels.tolist()) == [0, 0, 1, 1]


def test_classification_crops_train_a_plain_pytorch_model(loader_config):
    """Models that do not scale 8-bit images themselves accept the crops."""
    model = nn.Sequential(nn.Conv2d(3, 2, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    [batch] = build_dataloader(loader_config("crop_to_box", task="classification"))

    loss, _ = prediction_loss(model, batch, criterion=nn.CrossEntropyLoss())
    loss.backward()

    assert batch[0].max() <= 1
    assert torch.isfinite(loss)
    assert torch.count_nonzero(model[0].weight.grad)


# --- Recipes ----------------------------------------------------------------


@pytest.fixture
def compose_recipe():
    """Compose recipes with registered schemas and isolated Hydra state."""
    register_configs()
    GlobalHydra.instance().clear()

    def build(conf_root, name, overrides=()):
        with initialize_config_dir(version_base=None, config_dir=str(conf_root)):
            return compose(config_name=name, overrides=list(overrides))

    yield build
    GlobalHydra.instance().clear()


@pytest.mark.parametrize("conf_root", _CONF_ROOTS, ids=["production", "templates"])
def test_only_the_detection_recipe_pads(compose_recipe, conf_root):
    fits = {
        path.stem: compose_recipe(conf_root, f"runs/{path.stem}").data.fit
        for path in (conf_root / "runs").glob("*.yaml")
    }

    assert fits.pop("detection") is ImageFit.pad
    assert set(fits.values()) <= {ImageFit.resize}


def test_fit_is_a_validated_override(compose_recipe):
    cfg = compose_recipe(_CONF_ROOTS[0], "runs/detection", ["data.fit=crop_to_box"])
    assert cfg.data.fit is ImageFit.crop_to_box

    with pytest.raises(ConfigCompositionException):
        compose_recipe(_CONF_ROOTS[0], "runs/detection", ["data.fit=stretch"])
