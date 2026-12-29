"""Test the checks that compare a recipe, its Dataset, and its model."""

from __future__ import annotations

import json
import runpy
import shutil
from pathlib import Path

import cv2
import pytest
from hydra import compose, initialize_config_dir
from scripts.coco_detection import convert_coco_cat_vs_not_cat_detections

from sightkit_learn.config.requirements import (
    Finding,
    check_annotation_type,
    check_box_files,
    check_dataset_classes,
    check_image_files,
    check_recipe_model,
    sample_box_files,
    used_annotation_types,
)
from sightkit_learn.config.schema import WeightsConfig
from sightkit_learn.config.store import register_configs
from sightkit_learn.data import coco_to_yolo
from sightkit_learn.io_utils import DatasetSource

CONF = Path(__file__).resolve().parents[1] / "feral-vision" / "conf"
IMAGES = ["images/a.jpg", "images/b.jpg"]
CUSTOM_LOADER = "train.dataloader={_target_: torch.utils.data.DataLoader}"


def _recipe(*overrides, name="detection"):
    register_configs()
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        return compose(config_name=f"runs/{name}", overrides=list(overrides))


def _model_finding(name, *overrides):
    [finding] = [f for f in check_recipe_model(_recipe(*overrides)) if f.name == name]
    return finding


@pytest.mark.parametrize(
    ("overrides", "status", "detail"),
    [
        ([], "PASS", "model for detection"),
        (["model=yolo11n-pose"], "FAIL", "model for pose"),
        (["model=yolo11n_cls"], "FAIL", "model for classification"),
        (["model=yolo11n_seg"], "FAIL", "model for instance_segmentation"),
        (["model=yolo11n_seg", "train.task=seg_instance"], "PASS", "instance"),
        (["train.task=detect"], "FAIL", "'detect' is unknown"),
        (["train.task=generic"], "WARN", "names no task"),
        (["model=net"], "WARN", "states no task"),
        (["model.architecture.id=mine.pt"], "WARN", "no published architecture"),
        (["model.architecture.source=hf_hub"], "PASS", "builds the head"),
        (["model.architecture.source=ultralytic"], "FAIL", "is unknown"),
    ],
)
def test_task_is_compared_with_the_model(overrides, status, detail):
    finding = _model_finding("model_task", *overrides)
    assert finding.status == status
    assert detail in finding.detail


def test_local_hugging_face_weights_state_no_task():
    cfg = _recipe("model.architecture.source=hf_hub")
    cfg.model.weights = WeightsConfig(source="hf_hub", id=["m.pt"], location="/w")
    assert check_recipe_model(cfg)[0].status == "WARN"


@pytest.mark.parametrize(
    ("overrides", "status", "detail"),
    [
        ([], "PASS", "has 2 classes"),
        (
            ["train.num_classes=5", "data.class_similarity=[]"],
            "FAIL",
            "is 5; the model has 2",
        ),
        (["data.class_similarity=[1.0]"], "FAIL", "class_similarity has 1"),
        (["model=yolo11n_default"], "FAIL", "the model has 80"),
        (["model=yolo11n"], "WARN", "states no class count"),
        (["+model.details.output_size={classes: 3}"], "PASS", "has 2 classes"),
        (["model=yolo11n", "+model.details.output_size={classes: 3}"], "FAIL", "3"),
        (["model.architecture.num_classes=4"], "FAIL", "disagrees"),
        (["train.task=generic", "train.num_classes=0"], "WARN", "needs no classes"),
        (
            ["model=yolo11n", "train.num_classes=0", "data.class_similarity=[]"],
            "FAIL",
            "must be positive",
        ),
    ],
)
def test_class_count_is_compared_with_the_model_head(overrides, status, detail):
    finding = _model_finding("model_classes", *overrides)
    assert finding.status == status
    assert detail in finding.detail


def test_hugging_face_num_labels_sets_the_head():
    """The pretrained classes do not matter when num_labels replaces the head."""
    finding = _model_finding(
        "model_classes",
        "model=net",
        "model.architecture.source=hf_hub",
        "+model.architecture.kwargs={num_labels: 2}",
        "+model.details.output_size={classes: 1000}",
    )
    assert finding.status == "PASS"


def test_torchvision_class_count_can_include_the_background():
    """Call the one check, because inspecting a Hub model needs the network."""
    from sightkit_learn.config.requirements import _check_model_classes

    finding = _check_model_classes(
        _recipe(
            "model=net",
            "model.architecture.source=torch_hub",
            "+model.architecture.kwargs={num_classes: 3}",
        )
    )
    assert finding.status == "WARN"
    assert "background" in finding.detail


@pytest.mark.parametrize(
    ("overrides", "status", "detail"),
    [
        ([], "PASS", "is 640"),
        (["data.image_size=320"], "WARN", "expects [640, 640]"),
        (["data.image_size=641"], "FAIL", "size_divisor"),
        (["data.image_size=0"], "FAIL", "must be positive"),
        (["model.details.min_input_size=[640,672]"], "FAIL", "min_input_size"),
        (["model=net"], "FAIL", "fixed_input_size"),
        (["model.details.input_size=null"], "WARN", "no input_size"),
        ([CUSTOM_LOADER, "data.image_size=641"], "WARN", "not checked"),
    ],
)
def test_image_size_is_compared_with_the_model(overrides, status, detail):
    finding = _model_finding("image_size", *overrides)
    assert finding.status == status
    assert detail in finding.detail


def test_image_size_that_a_custom_loader_reads_is_checked():
    cfg = _recipe("model=yolo11n", "data.image_size=230", name="atrw_reid")
    assert check_recipe_model(cfg)[-1].status == "FAIL"


@pytest.mark.parametrize(
    ("overrides", "files", "status", "detail"),
    [
        ([], ["a.txt", "b.txt"], "PASS", "all 2 images"),
        ([], ["a.txt", "b.png"], "FAIL", "1 of 2 images have no BBox"),
        ([], ["instances.json"], "FAIL", "2 of 2"),
        ([], ["a.txt", "sub/b.txt"], "FAIL", "such as b.jpg"),
        ([], [], "FAIL", "2 of 2"),
        (["train.task=semantic_segmentation"], ["a.png", "b.PNG"], "PASS", "Mask"),
        (["train.task=semantic_segmentation"], ["a.txt", "b.txt"], "FAIL", "Mask"),
        (
            ["train.task=semantic_segmentation", "data.fit=crop_to_box"],
            ["a.txt", "b.txt"],
            "FAIL",
            "no MaskAnnotation",
        ),
        (["train.task=pose"], ["a.txt", "b.png"], "WARN", "no annotation rule"),
        (["train.task=pose"], ["a.txt", "b.json"], "FAIL", "1 of 2"),
        ([CUSTOM_LOADER], ["instances.json"], "WARN", "not checked"),
    ],
)
def test_every_image_needs_the_annotation_type_of_its_task(
    overrides, files, status, detail
):
    files = [*IMAGES, *(f"annotations/{file}" for file in files)]
    finding = check_annotation_type(_recipe(*overrides), files)
    assert finding.status == status
    assert detail in finding.detail


@pytest.mark.parametrize("name", ["a.jpg", "a.JPEG", "a.png", "a.gif", "a.webp"])
def test_every_documented_image_format_passes(name):
    assert check_image_files(_recipe(), [f"images/{name}"]).status == "PASS"


@pytest.mark.parametrize(
    ("name", "advice"),
    [
        ("a.bmp", "convert_images.py"),
        ("a.heic", "Convert HEIC images"),
        ("a.jp2", "(.jp2)"),
        ("a.dng", "(.dng)"),
        ("notes.txt", "(.txt)"),
        ("photo", "(no suffix)"),
    ],
)
def test_every_other_file_in_images_fails(name, advice):
    finding = check_image_files(_recipe(), ["images/b.jpg", f"images/{name}"])
    assert finding.status == "FAIL"
    assert f"cannot read 1 of 2 files in images/, such as {name}" in finding.detail
    assert advice in finding.detail


CROPS = ["model=net", "train.task=classification", "data.fit=crop_to_box"]


@pytest.mark.parametrize(
    ("overrides", "status", "detail"),
    [
        ([], "PASS", "states no normalization"),
        (["model.architecture.source=torch_hub"], "WARN", "no image_mean"),
        (
            ["model.details.image_mean=[0,0,0]", "model.details.image_std=[1,1,1]"],
            "PASS",
            "mean [0.0, 0.0, 0.0]",
        ),
        (["model.details.image_mean=[0,0,0]"], "FAIL", "or neither"),
        (
            ["model.details.image_mean=[0]", "model.details.image_std=[1]"],
            "FAIL",
            "in_channels is 3",
        ),
        (
            ["model.details.image_mean=[0,0,0]", "model.details.image_std=[1,0,1]"],
            "FAIL",
            "must be positive",
        ),
    ],
)
def test_normalization_of_classification_crops(overrides, status, detail):
    finding = _model_finding("image_normalization", *CROPS, *overrides)
    assert finding.status == status
    assert detail in finding.detail


@pytest.mark.parametrize("overrides", [[], [*CROPS, CUSTOM_LOADER]])
def test_normalization_is_checked_only_where_the_loader_applies_it(overrides):
    names = [finding.name for finding in check_recipe_model(_recipe(*overrides))]
    assert "image_normalization" not in names


def test_images_only_in_subfolders_are_not_read_by_the_built_in_loader():
    finding = check_image_files(_recipe(), ["images/x/a.jpg", "annotations/a.txt"])
    assert finding.status == "FAIL"


@pytest.mark.parametrize(
    ("names", "status"),
    [
        ("names:\n  0: cat\n  1: not-cat\n", "PASS"),
        ("names: [cat, not-cat]\n", "PASS"),
        ("names:\n  0: cat\n", "FAIL"),
        ("path: data\n", "WARN"),
        ("names: cat\n", "FAIL"),
        (None, "WARN"),
    ],
)
def test_class_count_is_compared_with_the_dataset_names(names, status):
    assert check_dataset_classes(_recipe(), IMAGES, names).status == status


@pytest.mark.parametrize(("classes", "status"), [(107, "PASS"), (106, "FAIL")])
def test_class_folders_are_counted_for_image_folder(classes, status):
    files = [f"images/{i}/{n}.jpg" for i in range(classes) for n in "ab"]
    assert check_dataset_classes(_recipe(name="atrw_reid"), files).status == status


@pytest.mark.parametrize("tree", ["feral-vision", "src/templates"])
@pytest.mark.parametrize(
    ("overrides", "code", "line"),
    [
        ([], 0, "PASS image_size"),
        (["data.image_size=320"], 0, "WARN image_size"),
        (["data.image_size=641"], 1, "FAIL image_size"),
        (["model.details=null"], 1, "FAIL image_channels"),
    ],
)
def test_script_fails_only_when_the_recipe_does_not_fit(
    tree, overrides, code, line, capsys
):
    script = CONF.parents[1] / tree / "scripts" / "check_recipe.py"
    assert runpy.run_path(str(script))["main"](["detection", *overrides]) == code
    assert line in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Whole Datasets: real photos, labels from this repository's converters
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures"
# The animal categories of COCO 2017, with their official ids.
COCO_ANIMALS = (
    "bird cat dog horse sheep cow elephant bear zebra giraffe".split()  # ids 16 to 25
)
ANIMAL_RECIPE = [
    "train.num_classes=10",
    "data.class_similarity=[]",
    "model.architecture.output_size.classes=10",
]
MASK_RECIPE = ["train.task=semantic_segmentation"]


def _write_coco(root: Path) -> Path:
    """Copy the pet photos and describe them as COCO does; the last has no object."""
    shutil.copytree(FIXTURES / "images", root / "images")
    images, annotations = [], []
    for index, path in enumerate(sorted((root / "images").iterdir())):
        height, width = cv2.imread(str(path)).shape[:2]
        images.append(
            {"id": index, "file_name": path.name, "width": width, "height": height}
        )
        left, top, right, bottom = width // 5, height // 5, width // 2, height // 2
        annotations.append(
            {
                "id": index,
                "image_id": index,
                # Cat breeds have capital letters in the Oxford-IIIT Pet file names.
                "category_id": 17 if path.name[0].isupper() else 18,
                "iscrowd": 0,
                "bbox": [left, top, right - left, bottom - top],
                "segmentation": [[left, top, right, top, right, bottom, left, bottom]],
            }
        )
    document = {
        "images": images,
        "annotations": annotations[:-1],
        "categories": [{"id": 16 + i, "name": n} for i, n in enumerate(COCO_ANIMALS)],
    }
    instances = root.parent / "instances.json"
    instances.write_text(json.dumps(document))
    return instances


def _boxes(root):
    convert_coco_cat_vs_not_cat_detections(
        _write_coco(root), root / "images", root / "annotations"
    )


def _polygons(root):
    """COCO polygons; the image without objects gets an empty file, as YOLO allows."""
    instances = _write_coco(root)
    coco_to_yolo.convert(instances, root / "annotations")
    coco_to_yolo._build_names_yaml(instances, root / "annotations" / "names.yaml")
    (root / "annotations" / "scottish_terrier_166.txt").touch()


def _polygons_without_empty_file(root):
    coco_to_yolo.convert(_write_coco(root), root / "annotations")


def _masks(root):
    shutil.copytree(FIXTURES / "images", root / "images")
    shutil.copytree(FIXTURES / "annotations", root / "annotations")


def _first_image_as(suffix):
    def build(root):
        _boxes(root)
        path = root / "images" / "Bengal_48.jpg"
        cv2.imwrite(str(path.with_suffix(suffix)), cv2.imread(str(path)))
        path.unlink()

    return build


def _finder_file(root):
    _boxes(root)
    (root / "images" / ".DS_Store").touch()


def _validation_subfolder(root):
    _boxes(root)
    (root / "images" / "val2017").mkdir()
    path = root / "images" / "Bengal_48.jpg"
    path.rename(root / "images" / "val2017" / path.name)


def _dataset_findings(root: Path, cfg) -> list[Finding]:
    files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    names = root / "annotations" / "names.yaml"
    findings = [
        check_image_files(cfg, files),
        check_annotation_type(cfg, files),
        check_dataset_classes(
            cfg, files, names.read_text() if names.exists() else None
        ),
    ]
    if sample := sample_box_files(cfg, files):
        findings.append(check_box_files(cfg, [root / file for file in sample]))
    return findings


@pytest.mark.parametrize(
    ("build", "overrides", "problem"),
    [
        (_boxes, [], None),
        (_masks, MASK_RECIPE, None),
        (_first_image_as(".png"), [], None),
        (_first_image_as(".webp"), [], None),
        (_first_image_as(".bmp"), [], "image_files"),
        (_first_image_as(".tif"), [], "image_files"),
        (_finder_file, [], "annotation_type"),
        (_boxes, MASK_RECIPE, "annotation_type"),
        (_polygons, ANIMAL_RECIPE, "box_files"),
        (_polygons_without_empty_file, ANIMAL_RECIPE, "annotation_type"),
    ],
)
def test_checks_agree_with_the_loader_on_real_datasets(
    tmp_path, build, overrides, problem
):
    """The checks block a Dataset exactly when the built-in loader cannot read it."""
    root = tmp_path / "payload"
    root.mkdir()
    build(root)
    cfg = _recipe(*overrides)

    failed = {f.name for f in _dataset_findings(root, cfg) if f.status == "FAIL"}
    try:
        source = DatasetSource(root, annotation_types=used_annotation_types(cfg))
        loaded = [source.load(index) for index in range(len(source))]
    except (FileNotFoundError, RuntimeError, ValueError):
        loaded = []

    assert bool(loaded) == (not failed)
    assert problem in failed if problem else len(loaded) == 8


def test_images_that_the_loader_ignores_give_a_warning(tmp_path):
    root = tmp_path / "payload"
    root.mkdir()
    _validation_subfolder(root)
    finding = _dataset_findings(root, _recipe())[0]
    assert finding.status == "WARN"
    assert "ignores 1 files" in finding.detail


@pytest.mark.parametrize(
    ("names", "detail"),
    [
        ("names:\n  17: cat\n  18: dog\n", "ids 17, 18"),
        ("names:\n  1: cat\n  2: dog\n", "ids 1, 2"),
        ("names:\n  0: cat\n  1: other: dog\n", "not valid YAML"),
    ],
)
def test_names_must_number_the_classes_from_zero(names, detail):
    """Keep COCO's own ids, count from 1, or leave a colon in a name unquoted."""
    finding = check_dataset_classes(_recipe(), IMAGES, names)
    assert finding.status == "FAIL"
    assert detail in finding.detail


@pytest.mark.parametrize(
    ("text", "status", "detail"),
    [
        ("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n", "PASS", "2 boxes"),
        ("1 0.5 0.5 0.2 0.2 0.91\n", "PASS", "1 boxes"),
        ("", "WARN", "0 boxes"),
        ("17 0.5 0.5 0.2 0.2\n", "FAIL", "class id 17"),
        ("0 320 240 100 80\n", "FAIL", "passes the image edge"),
        ("0 0.1 0.1 0.4 0.1 0.4 0.5 0.1 0.5\n", "FAIL", "9 values"),
    ],
)
def test_label_rows_are_boxes_of_known_classes(tmp_path, text, status, detail):
    """COCO ids, pixel coordinates, and polygons are the usual export mistakes."""
    label = tmp_path / "a.txt"
    label.write_text(text)
    finding = check_box_files(_recipe(), [label])
    assert finding.status == status
    assert detail in finding.detail
    assert str(tmp_path) not in finding.detail


@pytest.mark.parametrize(("count", "sampled"), [(3, 3), (20, 20), (21, 11), (5000, 20)])
def test_label_sample_is_small_and_covers_the_dataset(count, sampled):
    stems = [f"{index:012d}" for index in range(count)]  # COCO file names
    files = [f"images/{s}.jpg" for s in stems] + [f"annotations/{s}.txt" for s in stems]
    sample = sample_box_files(_recipe(), [*files, "annotations/classes.txt"])
    assert len(sample) == sampled
    assert sample[0] == f"annotations/{stems[0]}.txt"


@pytest.mark.parametrize("overrides", [MASK_RECIPE, [CUSTOM_LOADER]])
def test_no_box_file_is_read_when_the_loader_needs_none(overrides):
    files = ["images/a.jpg", "annotations/a.txt"]
    assert sample_box_files(_recipe(*overrides), files) == []
