"""Contracts for fitting images, boxes, and masks to one training size."""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import ExifTags, Image, ImageOps
from torch.testing import make_tensor
from torchvision.io import ImageReadMode
from torchvision.models import ResNet18_Weights
from torchvision.ops import box_convert
from torchvision.transforms.v2 import functional as F
from torchvision.tv_tensors import BoundingBoxes
from ultralytics.data.augment import LetterBox

from sightkit_learn.config.requirements import (
    required_image_channels,
    used_annotation_types,
)
from sightkit_learn.config.schema import (
    ArchitectureDetails,
    DataConfig,
    ImageFit,
    ModelConfig,
    SourceConfig,
    TrainConfig,
)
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
from sightkit_learn.data.transforms import MASK_FILL, FitImage, crop_window
from sightkit_learn.inference.postprocess import masks_to_boxes
from sightkit_learn.io_utils import DatasetSource
from sightkit_learn.training.trainer import build_dataloader


@pytest.fixture
def write_sample(tmp_path):
    """Write image and YOLO label pairs into one Dataset folder."""
    for folder in ("images", "annotations"):
        (tmp_path / folder).mkdir()

    def write(name, pixels, rows=""):
        Image.fromarray(pixels).save(tmp_path / "images" / name)
        (tmp_path / "annotations" / name).with_suffix(".txt").write_text(rows)
        return tmp_path

    return write


@pytest.fixture
def yolo_root(write_sample):
    """Write images of mixed sizes and channels with normalized YOLO boxes."""
    for name, shape, rows in (
        ("a_wide_rgb.png", (40, 80, 3), "0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n"),
        ("b_tall_gray.png", (60, 30), "1 0.5 0.5 0.5 0.5\n"),
        ("c_square_rgba.png", (50, 50, 4), "0 0.1 0.1 0.2 0.2\n"),
        ("d_empty_rgb.png", (20, 70, 3), ""),
    ):
        root = write_sample(name, np.full(shape, 200, dtype=np.uint8), rows)
    return root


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


def _image(image_size, channels=3, dtype=torch.uint8):
    """Build a random ``(C, H, W)`` image."""
    high = 1 if dtype.is_floating_point else 256
    return make_tensor(
        (channels, *image_size), dtype=dtype, device="cpu", low=0, high=high
    )


def _hwc(image):
    return image.permute(1, 2, 0).numpy()


def _yolo(rows, image_size):
    """Build a box annotation from pixel XYXY rows, with class ids 0, 1, ..."""
    height, width = image_size
    corners = torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)
    boxes = box_convert(corners, "xyxy", "cxcywh")
    boxes /= torch.tensor([width, height, width, height])
    return BBoxAnnotation(Path("a.txt"), boxes.numpy(), np.arange(len(corners)))


def _corners(annotation, size):
    """Return the pixel XYXY rows of a box annotation on a square image."""
    return box_convert(torch.from_numpy(annotation.boxes), "cxcywh", "xyxy") * size


def test_image_transforms_do_not_import_torchvision():
    code = (
        "import sys, numpy as np; from sightkit_learn.data.transforms import FitImage;"
        "FitImage(8)(np.zeros((4, 6, 3), np.uint8));"
        "sys.exit('torchvision' in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("fit", list(ImageFit))
@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16, torch.float32])
def test_fit_keeps_channels_and_type_and_pickles(fit, channels, dtype):
    """The transform pickles for loader workers."""
    transform = pickle.loads(pickle.dumps(FitImage(20, fit)))
    image = _image((17, 11), channels, dtype)

    fitted, _ = transform(image, [_yolo([[2, 3, 8, 9]], (17, 11))])

    assert fitted.shape == (channels, 20, 20)
    assert fitted.dtype == image.dtype
    assert transform(image).shape == (channels, 20, 20)


@pytest.mark.parametrize("fit", ["resize", "pad"])
def test_fit_accepts_the_images_that_torchvision_datasets_yield(fit):
    image = _image((17, 11))

    fitted = FitImage(20, fit)(Image.fromarray(_hwc(image)))

    torch.testing.assert_close(fitted, FitImage(20, fit)(image))


@pytest.mark.parametrize("image_size", [(17, 11), (64, 64), (50, 90)])
@pytest.mark.parametrize("channels", [1, 3])
def test_resize_and_crop_match_opencv(image_size, channels):
    """The whole image shrinks to 10 pixels; the crop of the small box grows."""
    image = _image(image_size, channels)
    boxes = [[2, 3, 8, 9]]
    top, left, height, width = crop_window(np.array(boxes), image_size, 0.1)
    window = _hwc(image)[top : top + height, left : left + width]

    resized = FitImage(10)(image)
    cropped, _ = FitImage(10, "crop_to_box", margin=0.1)(
        image, [_yolo(boxes, image_size)]
    )

    shrunk = cv2.resize(_hwc(image), (10, 10), interpolation=cv2.INTER_AREA)
    grown = cv2.resize(window, (10, 10), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_array_equal(_hwc(resized), np.atleast_3d(shrunk))
    np.testing.assert_array_equal(_hwc(cropped), np.atleast_3d(grown))


@pytest.mark.parametrize(
    "image_size", [(17, 11), (30, 50), (20, 47), (33, 32), (40, 40), (200, 90)]
)
def test_pad_equals_ultralytics_letterbox(image_size):
    """Training sees the same pixels as Ultralytics' own models do."""
    image = _image(image_size)
    expected = LetterBox(new_shape=(40, 40), center=True)(image=_hwc(image))

    np.testing.assert_array_equal(_hwc(FitImage(40, "pad")(image)), expected)


@pytest.mark.parametrize(
    ("fit", "image_size", "region"),
    [
        ("resize", (20, 40), (0, 0, 20, 40)),
        ("resize", (40, 20), (0, 0, 40, 20)),
        ("pad", (20, 40), (-10, 0, 40, 40)),
        ("pad", (40, 20), (0, -10, 40, 40)),
        ("crop_to_box", (20, 40), (6, 1, 12, 12)),
    ],
)
def test_boxes_match_torchvision(fit, image_size, region):
    """TorchVision moves the boxes in the same way when it resizes the region."""
    rows = [[4, 6, 12, 16], [2, 8, 10, 18]]
    boxes = BoundingBoxes(
        rows, dtype=torch.float32, format="XYXY", canvas_size=image_size
    )
    expected = F.resized_crop(boxes, *region, size=[20, 20])

    _, [moved] = FitImage(20, fit, margin=0.0)(
        _image(image_size), [_yolo(rows, image_size)]
    )

    torch.testing.assert_close(
        _corners(moved, 20), expected.as_subclass(torch.Tensor), rtol=0, atol=1e-4
    )
    assert moved.class_ids.tolist() == [0, 1]


@pytest.mark.parametrize("fit", list(ImageFit))
@pytest.mark.parametrize("image_size", [(60, 100), (100, 60), (240, 130)])
def test_image_boxes_and_mask_cover_the_same_region(fit, image_size):
    """An animal in a corner stays under its box and its mask."""
    first, second = [5, 8, 25, 48], [35, 20, 45, 30]
    mask = np.zeros(image_size, dtype=np.uint8)
    mask[8:48, 5:25] = 3
    mask[20:30, 35:45] = 7
    image = torch.from_numpy(np.where(mask == 3, 255, 0).astype(np.uint8))[None]

    fitted, [boxes, moved] = FitImage(128, fit)(
        image, [_yolo([first, second], image_size), MaskAnnotation(Path("a"), mask)]
    )

    corners = _corners(boxes, 128)
    moved_mask = torch.from_numpy(moved.mask)
    # Pixels above 200 belong to the animal: the pad border is 114.
    for region, box, tolerance in (
        (moved_mask == 3, corners[:1], 1),
        (moved_mask == 7, corners[1:], 1),
        (fitted[0] > 200, corners[:1], 2),
    ):
        torch.testing.assert_close(masks_to_boxes(region), box, rtol=0, atol=tolerance)
    assert set(np.unique(moved.mask)) <= {0, 3, 7, MASK_FILL}


def test_pad_marks_only_the_border_of_a_mask():
    mask = MaskAnnotation(Path("a.png"), np.ones((10, 20), dtype=np.uint8))

    _, [moved] = FitImage(20, "pad")(_image((10, 20)), [mask])

    assert (moved.mask[5:15] == 1).all()
    assert (moved.mask[:5] == MASK_FILL).all()
    assert (moved.mask[15:] == MASK_FILL).all()


def test_crop_to_box_without_boxes_resizes_the_whole_image():
    image = _image((30, 50))

    cropped, [boxes] = FitImage(16, "crop_to_box")(image, [_yolo([], (30, 50))])

    torch.testing.assert_close(cropped, FitImage(16)(image))
    assert boxes.boxes.shape == (0, 4)
    assert boxes.class_ids.shape == (0,)


@pytest.mark.parametrize(
    "row",
    ["0.5 0.5 0 0.2", "0.5 0.5 0.2 0", "0.1 0.5 0.3 0.2", "0.5 0.95 0.2 0.2"],
    ids=["no-width", "no-height", "past-left", "past-bottom"],
)
def test_a_box_without_a_size_or_past_the_edge_fails(tmp_path, row):
    path = tmp_path / "a.txt"
    path.write_text(f"0 0.5 0.5 0.2 0.2\n1 {row}\n")
    boxes = np.array([row.split()], dtype=np.float32)

    with pytest.raises(ValueError, match="a.txt: box 2 .* passes the image edge"):
        BBoxAnnotation(path).load()
    with pytest.raises(ValueError, match="passes the image edge"):
        FitImage(20)(_image((20, 20)), [BBoxAnnotation(path, boxes, np.array([1]))])


@pytest.mark.parametrize("fit", list(ImageFit))
def test_a_label_rounded_at_the_image_edge_is_valid(tmp_path, fit):
    path = tmp_path / "a.txt"
    path.write_text("5 0.100000 0.500000 0.200001 1.000000\n")

    _, [moved] = FitImage(20, fit)(_image((20, 20)), [BBoxAnnotation(path).load()])

    assert moved.class_ids.tolist() == [5]


@pytest.mark.parametrize(
    ("dtype", "gray"),
    [(np.uint8, 114), (np.uint16, 29298), (np.float32, 114 / 255)],
)
def test_pad_gray_follows_the_image_range(dtype, gray):
    fitted = FitImage(20, "pad")(torch.from_numpy(np.zeros((1, 10, 20), dtype)))

    assert fitted[0, 0, 0].item() == pytest.approx(gray)
    assert fitted[0, 10, 10].item() == 0


# --- Datasets ---------------------------------------------------------------


@pytest.mark.parametrize(
    "dataset_class", [AnnotationDataset, StreamingAnnotationDataset]
)
def test_datasets_return_normalized_boxes_after_the_joint_transform(
    yolo_root, dataset_class
):
    dataset = dataset_class(
        DatasetSource(yolo_root),
        transforms=FitImage(80, "pad"),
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

    _, moved = FitImage(20, "crop_to_box", margin=0.0)(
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


@pytest.mark.parametrize("suffix", ["png", "jpg", "webp", "gif"])
@pytest.mark.parametrize(
    ("mode", "channels"), [(ImageReadMode.GRAY, 1), (ImageReadMode.RGB, 3)]
)
def test_source_mode_applies_to_every_image_format(
    write_sample, suffix, mode, channels
):
    root = write_sample(f"a.{suffix}", _hwc(_image((6, 8))))

    image, _ = DatasetSource(root, mode=mode).load(0)

    assert image.shape == (channels, 6, 8)


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize(
    ("suffix", "options"),
    [("png", {}), ("jpg", {"quality": 100}), ("webp", {"lossless": True})],
)
def test_source_loads_the_upright_image(write_sample, suffix, options, orientation):
    """The pixels must equal those that Pillow turns upright, as viewers show them."""
    pixels = np.zeros((16, 32, 3), np.uint8)
    pixels[:8], pixels[:, :16, 0] = 90, 200  # four different corners
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    root = write_sample(f"a.{suffix}", pixels)
    path = root / "images" / f"a.{suffix}"
    Image.fromarray(pixels).save(path, exif=exif, **options)

    image, _ = DatasetSource(root, mode=ImageReadMode.RGB).load(0)

    with Image.open(path) as stored:
        upright = np.asarray(ImageOps.exif_transpose(stored).convert("RGB"))
    np.testing.assert_allclose(_hwc(image).astype(int), upright.astype(int), atol=2)


@pytest.mark.parametrize("mode", [ImageReadMode.GRAY, ImageReadMode.RGB])
def test_source_names_an_animation_that_it_cannot_load(write_sample, mode):
    root = write_sample("a.gif", _hwc(_image((6, 8))))
    frames = [Image.new("RGB", (8, 6), color) for color in ("red", "blue")]
    frames[0].save(root / "images" / "a.gif", save_all=True, append_images=frames[1:])

    with pytest.raises(ValueError, match="a.gif is an animation with 2 images"):
        DatasetSource(root, mode=mode).load(0)


def test_source_loads_annotations_without_the_image(yolo_root):
    source = DatasetSource(yolo_root)
    (yolo_root / "images" / "a_wide_rgb.png").unlink()

    [annotation] = source.load_annotations(0)

    assert annotation.class_ids.tolist() == [0, 1]


def test_box_crop_dataset_has_one_labeled_sample_per_box(write_sample):
    image = np.zeros((40, 80, 3), dtype=np.uint8)
    image[10:30, 10:30] = 50
    image[10:30, 50:70] = 150
    root = write_sample("pair.png", image, "4 0.25 0.5 0.25 0.5\n2 0.75 0.5 0.25 0.5\n")

    dataset = BoxCropDataset(
        DatasetSource(root), FitImage(16, "crop_to_box", margin=0.0)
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


@pytest.mark.parametrize(
    ("in_channels", "details", "message"),
    [
        (None, False, "is not set"),
        (None, True, "is not set"),
        (0, True, "must be positive"),
        (4, True, "reads only 1"),
    ],
)
def test_loader_requires_a_channel_count_it_can_read(
    loader_config, in_channels, details, message
):
    with pytest.raises(ValueError, match=message):
        build_dataloader(loader_config(in_channels=in_channels, details=details))


def test_a_configured_loader_may_use_other_channel_counts(loader_config):
    cfg = loader_config(in_channels=4)
    cfg.train.dataloader = {"_target_": "torch.utils.data.DataLoader"}

    assert required_image_channels(cfg) == 4


@pytest.mark.parametrize("fit", ["resize", "pad", "crop_to_box"])
def test_detection_never_opens_a_mask_beside_the_boxes(loader_config, yolo_root, fit):
    for image in (yolo_root / "images").iterdir():
        (yolo_root / "annotations" / image.name).write_bytes(b"not an image")

    [batch] = build_dataloader(loader_config(fit))

    assert batch.images.shape == (4, 3, 32, 32)
    assert batch.boxes.shape == (4, 4)


@pytest.mark.parametrize(
    ("task", "fit", "expected"),
    [
        ("detection", "pad", (BBoxAnnotation,)),
        ("detection", "crop_to_box", (BBoxAnnotation,)),
        ("classification", "crop_to_box", (BBoxAnnotation,)),
        ("classification", "resize", None),
        ("segmentation", "resize", (MaskAnnotation,)),
        ("segmentation", "crop_to_box", (MaskAnnotation, BBoxAnnotation)),
        ("pose", "resize", None),
    ],
)
def test_each_task_reads_only_the_annotations_it_uses(
    loader_config, task, fit, expected
):
    assert used_annotation_types(loader_config(fit, task=task)) == expected


def test_source_reports_an_image_without_a_used_annotation(yolo_root):
    with pytest.raises(FileNotFoundError, match="of type MaskAnnotation"):
        DatasetSource(yolo_root, annotation_types=(MaskAnnotation,))


def test_classification_crops_form_labeled_batches(loader_config):
    [(images, labels)] = build_dataloader(
        loader_config("crop_to_box", task="classification")
    )

    assert images.shape == (4, 3, 32, 32)
    assert images.dtype == torch.float32
    assert images.min() >= 0
    assert images.max() <= 1
    assert labels.dtype == torch.int64
    assert sorted(labels.tolist()) == [0, 0, 1, 1]


def test_classification_crops_get_the_normalization_of_the_model(
    loader_config, yolo_root
):
    """The crops must equal those that the preset of the weights normalizes."""
    preset = ResNet18_Weights.DEFAULT.transforms()
    cfg = loader_config("crop_to_box", task="classification")
    cfg.model.details.image_mean = list(preset.mean)
    cfg.model.details.image_std = list(preset.std)

    [(images, _)] = build_dataloader(cfg)

    gray = torch.full((3, 32, 32), 200, dtype=torch.uint8)  # as in yolo_root
    expected = F.normalize(
        F.to_dtype(gray, torch.float32, scale=True), preset.mean, preset.std
    )
    torch.testing.assert_close(images, expected.expand(4, -1, -1, -1))


@pytest.mark.parametrize("task", ["detection", "classification"])
def test_only_classification_crops_are_normalized(loader_config, task):
    """Detection losses scale and normalize their own images."""
    cfg = loader_config("crop_to_box", task=task)
    before = next(iter(build_dataloader(cfg)))
    cfg.model.details.image_mean = [0.5] * 3
    cfg.model.details.image_std = [0.25] * 3
    after = next(iter(build_dataloader(cfg)))

    if task == "detection":
        assert after.images.dtype == before.images.dtype == torch.uint8
    else:
        assert after[0].max() > 1 >= before[0].max()
