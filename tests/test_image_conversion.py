"""Test the conversion of images that the built-in loader cannot read.

The images are the official test files of Pillow.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from PIL import ExifTags, Image

from scripts import convert_images as convert_script
from sightkit_learn.config.requirements import check_image_files
from sightkit_learn.config.store import register_configs
from sightkit_learn.data.acquisition import IMAGE_SUFFIXES
from sightkit_learn.data.image_measurements import read_image_measurements
from sightkit_learn.io_utils import DatasetSource

ROOT = Path(__file__).resolve().parents[1]
FORMATS = ROOT / "tests" / "fixtures" / "image_formats"
PHOTO = ROOT / "tests" / "fixtures" / "images" / "Bengal_48.jpg"
BOX = "0 0.5 0.5 0.2 0.2\n"


def _workspace(root: Path, *images: Path) -> Path:
    """Write what an acquisition writes: a payload and its record."""
    for folder in ("images", "annotations"):
        (root / "payload" / folder).mkdir(parents=True)
    for image in images:
        shutil.copyfile(image, root / "payload" / "images" / image.name)
        (root / "payload" / "annotations" / f"{image.stem}.txt").write_text(BOX)
    record = {"dataset": "fixture", "source": {}, "provenance": {}}
    (root / "dataset-input.json").write_text(json.dumps(record))
    return root


def _compose(name: str, *overrides: str, tree: str = "feral-vision"):
    register_configs()
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / tree / "conf")):
        return compose(config_name=name, overrides=list(overrides))


def _convert(workspace: Path, *overrides: str, name: str = "png") -> Path:
    destination = workspace.with_name("converted")
    cfg = _compose(
        f"conversion/{name}",
        f"conversion.source={workspace}",
        f"conversion.destination={destination}",
        *overrides,
    )
    return convert_script.run(cfg.conversion)


def _image_finding(payload: Path):
    files = [p.relative_to(payload).as_posix() for p in payload.rglob("*.*")]
    return check_image_files(_compose("runs/detection"), files)


@pytest.mark.parametrize("output", ["png", "jpeg"])
@pytest.mark.parametrize("file", ["hopper.bmp", "hopper.tif", "hopper.avif"])
def test_converted_image_loads_with_its_annotation(tmp_path, file, output):
    """Preflight blocks the Dataset before the conversion, and the loader reads it after."""
    workspace = _workspace(tmp_path / "raw", FORMATS / file, PHOTO)
    blocked = _image_finding(workspace / "payload")
    assert blocked.status == "FAIL"
    assert "convert_images.py" in blocked.detail

    payload = _convert(workspace, name=output)

    assert _image_finding(payload).status == "PASS"
    source = DatasetSource(payload)
    photo, (image, [boxes]) = source.load(0)[0], source.load(1)
    assert len(source) == 2
    np.testing.assert_allclose(boxes.boxes, [[0.5, 0.5, 0.2, 0.2]])
    assert photo.shape[1:] == cv2.imread(str(PHOTO)).shape[:2]
    # hopper.bmp holds the same picture without compression.
    expected = np.asarray(Image.open(FORMATS / "hopper.bmp")).transpose(2, 0, 1)
    error = np.abs(image.numpy().astype(int) - expected).mean()
    lossless = output == "png" and file in {"hopper.bmp", "hopper.tif"}
    assert error == 0 if lossless else error < 10


def test_other_files_and_the_source_do_not_change(tmp_path):
    workspace = _workspace(tmp_path / "raw", FORMATS / "hopper.tif", PHOTO)

    payload = _convert(workspace)

    assert (payload / "images" / PHOTO.name).read_bytes() == PHOTO.read_bytes()
    assert (payload / "annotations" / "hopper.txt").read_text() == BOX
    assert (workspace / "payload" / "images" / "hopper.tif").is_file()
    assert {path.name for path in tmp_path.iterdir()} == {"raw", "converted"}


def test_record_keeps_the_source_and_adds_the_settings(tmp_path):
    images = [FORMATS / "tiff_strip_cmyk_jpeg.tif", FORMATS / "hopper.bmp"]
    workspace = _workspace(tmp_path / "raw", *images)

    payload = _convert(workspace, name="jpeg")

    record = json.loads((payload.parent / "dataset-input.json").read_text())
    assert record["dataset"] == "fixture"
    assert record["image_conversion"] == {
        "format": "jpeg",
        "quality": 95,
        "converted_images": {".bmp": 1, ".tif": 1},
        "changed_images": {"CMYK changed to RGB": 1},
        "random_seed": None,
    }


@pytest.mark.parametrize(
    ("file", "change", "output", "size", "mode"),
    [
        ("multipage.tiff", "extra pages dropped", "png", (10, 10), "RGB"),
        ("tiff_strip_cmyk_jpeg.tif", "CMYK changed to RGB", "png", (100, 100), "RGB"),
        ("transparency.avif", "transparency dropped", "jpeg", (64, 64), "RGB"),
        ("16bit.cropped.tif", "reduced to 8 bits", "jpeg", (64, 64), "L"),
        ("tiff_16bit_RGB.tiff", "reduced to 8 bits", "png", (100, 40), "RGB"),
    ],
)
def test_data_that_the_output_cannot_hold_is_dropped_with_a_message(
    tmp_path, caplog, file, change, output, size, mode
):
    payload = _convert(_workspace(tmp_path / "raw", FORMATS / file), name=output)

    assert f"1 images {change}" in caplog.text
    [converted] = (payload / "images").iterdir()
    with Image.open(converted) as image:
        assert (image.size, image.mode) == (size, mode)


def test_ten_bit_avif_is_reported_although_pillow_hides_it(tmp_path, caplog):
    photo = cv2.imread(str(PHOTO)).astype(np.uint16) * 4
    avif = tmp_path / "photo.avif"
    written = cv2.imwrite(str(avif), photo, [cv2.IMWRITE_AVIF_DEPTH, 10])
    assert written

    _convert(_workspace(tmp_path / "raw", avif))

    assert "1 images reduced to 8 bits" in caplog.text


def test_sixteen_bit_gray_stays_the_same_in_png(tmp_path):
    file = FORMATS / "16bit.cropped.tif"
    workspace = _workspace(tmp_path / "raw", file)

    payload = _convert(workspace)

    original = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    image, _ = DatasetSource(payload).load(0)
    np.testing.assert_array_equal(image[0], original)


def test_transparent_image_stays_transparent_in_png(tmp_path):
    payload = _convert(_workspace(tmp_path / "raw", FORMATS / "transparency.avif"))
    assert DatasetSource(payload).load(0)[0].shape == (4, 64, 64)


def test_rotated_tiff_becomes_upright(tmp_path, caplog):
    """Pillow's files 1 and 6 hold one picture, stored upright and rotated."""
    file = FORMATS / "g4_orientation_6.tif"

    payload = _convert(_workspace(tmp_path / "raw", file))

    with (
        Image.open(FORMATS / "g4_orientation_1.tif") as expected,
        Image.open(payload / "images" / "g4_orientation_6.png") as actual,
    ):
        assert actual.size == expected.size
        difference = np.asarray(actual, int) - np.asarray(expected.convert("L"), int)
    assert np.abs(difference).mean() < 0.7  # the limit in Pillow's own test
    assert "1 images rotated upright" in caplog.text


def test_rotated_uncompressed_gray_photo_becomes_upright(tmp_path):
    tiff = tmp_path / "photo.tif"
    with Image.open(PHOTO) as photo:
        gray = photo.convert("L")
    gray.save(tiff, tiffinfo={ExifTags.Base.Orientation: 6})
    expected = np.asarray(gray.transpose(Image.Transpose.ROTATE_270))

    payload = _convert(_workspace(tmp_path / "raw", tiff))

    image, _ = DatasetSource(payload).load(0)
    np.testing.assert_array_equal(image[0], expected)


def test_rotated_avif_becomes_upright(tmp_path, caplog):
    """OpenCV ignores the rotation and the mirroring, which transpose this image."""
    file = FORMATS / "rot1mir0.avif"

    payload = _convert(_workspace(tmp_path / "raw", file))

    actual = cv2.imread(str(payload / "images" / "rot1mir0.png"))
    np.testing.assert_array_equal(actual, cv2.imread(str(file)).transpose(1, 0, 2))
    assert "1 images rotated upright" in caplog.text


def test_images_that_would_share_a_name_stop_the_conversion(tmp_path):
    images = [FORMATS / "hopper.bmp", FORMATS / "hopper.tif"]
    workspace = _workspace(tmp_path / "raw", *images)

    with pytest.raises(ValueError, match="hopper.bmp and hopper.tif would both become"):
        _convert(workspace)


@pytest.mark.parametrize("photo", ["IMG_0001.HEIC", "DSC00001.HIF"])
def test_preflight_leaves_heic_to_the_user(photo):
    """Phones write .HEIC and cameras write .HIF; the converter reads neither."""
    finding = check_image_files(_compose("runs/detection"), [f"images/{photo}"])
    assert finding.status == "FAIL"
    assert "Convert HEIC images with a tool of your choice" in finding.detail
    assert "convert_images.py" not in finding.detail


def test_heic_stops_the_conversion(tmp_path):
    workspace = _workspace(tmp_path / "raw", FORMATS / "hopper.bmp")
    # Only the name is read, so any bytes stand in for a phone photo.
    shutil.copyfile(PHOTO, workspace / "payload" / "images" / "IMG_0001.HEIC")
    with pytest.raises(ValueError, match="with another tool first.*IMG_0001.HEIC"):
        _convert(workspace)
    assert not (tmp_path / "converted").exists()


def test_existing_destination_is_not_overwritten(tmp_path):
    workspace = _workspace(tmp_path / "raw", FORMATS / "hopper.bmp")
    _convert(workspace)

    with pytest.raises(FileExistsError):
        _convert(workspace)


def test_acquisition_and_measurements_accept_every_convertible_format(tmp_path):
    names = ["hopper.bmp", "multipage.tiff", "rot1mir0.avif"]
    workspace = _workspace(tmp_path / "raw", *(FORMATS / name for name in names))

    measured = read_image_measurements(workspace / "payload")

    assert [measurement.path.name for measurement in measured] == names
    assert {Path(name).suffix for name in names} <= IMAGE_SUFFIXES


def test_template_holds_the_same_converter():
    """The starter files must offer the command that preflight names."""
    for file in ("scripts/convert_images.py", "conf/conversion/png.yaml"):
        starter = ROOT / "src" / "templates" / file
        assert starter.read_text() == (ROOT / "feral-vision" / file).read_text()
