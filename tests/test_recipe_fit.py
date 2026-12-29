"""Test the checks that compare a recipe, its Dataset, and its model."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from sightkit_learn.config.requirements import (
    check_annotation_type,
    check_dataset_classes,
    check_recipe_model,
)
from sightkit_learn.config.schema import WeightsConfig
from sightkit_learn.config.store import register_configs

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
    ],
)
def test_class_count_is_compared_with_the_model_head(overrides, status, detail):
    finding = _model_finding("model_classes", *overrides)
    assert finding.status == status
    assert detail in finding.detail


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


def test_images_only_in_subfolders_are_not_read_by_the_built_in_loader():
    finding = check_annotation_type(_recipe(), ["images/x/a.jpg", "annotations/a.txt"])
    assert finding.status == "FAIL"


@pytest.mark.parametrize(
    ("names", "status"),
    [
        ("names:\n  0: cat\n  1: not-cat\n", "PASS"),
        ("names: [cat, not-cat]\n", "PASS"),
        ("names:\n  0: cat\n", "FAIL"),
        ("path: data\n", "WARN"),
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
