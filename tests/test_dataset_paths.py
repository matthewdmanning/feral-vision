"""Test the checks that match recipe paths and label file names to a Dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from sightkit_learn.config.dataset_paths import (
    check_label_file_names,
    check_recipe_paths,
    list_label_files,
    list_recipe_paths,
)

FILES = ["images/a.png", "images/b.png", "annotations/train.json", "labels.csv"]


def _recipe(dataloader):
    return OmegaConf.create(
        {"data": {"root": "/data"}, "train": {"dataloader": dataloader}}
    )


def _loader(**dataset):
    return {"_target_": "x.Loader", "dataset": dataset}


def test_a_recipe_without_a_dataloader_names_no_path():
    assert list_recipe_paths(_recipe(None)) == []
    assert check_recipe_paths(_recipe(None), FILES).status == "PASS"


def test_paths_that_exist_pass_and_the_root_is_skipped():
    loader = _loader(root="${data.root}", images="${data.root}/images")
    assert check_recipe_paths(_recipe(loader), FILES).status == "PASS"


def test_a_missing_path_is_named_with_the_count():
    loader = _loader(a="${data.root}/images", b="${data.root}/x", c="${data.root}/y")
    finding = check_recipe_paths(_recipe(loader), FILES)
    assert finding.status == "FAIL"
    assert "2 of 3" in finding.detail
    assert "first is x" in finding.detail


def test_a_folder_name_is_not_a_prefix_match():
    loader = _loader(a="${data.root}/image")
    assert check_recipe_paths(_recipe(loader), FILES).status == "FAIL"


def _coco(tmp_path: Path, names: list[str]) -> Path:
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"images": [{"file_name": n} for n in names]}))
    return path


def test_label_files_are_the_json_and_csv_files_in_the_dataset():
    loader = _loader(
        ann="${data.root}/annotations/train.json",
        csv="${data.root}/labels.csv",
        gone="${data.root}/annotations/gone.json",
        folder="${data.root}/images",
    )
    assert list_label_files(_recipe(loader), FILES) == [
        "annotations/train.json",
        "labels.csv",
    ]


def test_a_converted_image_keeps_its_old_name_in_the_coco_list(tmp_path):
    loader = _loader(ann="${data.root}/annotations/train.json")
    labels = {"annotations/train.json": _coco(tmp_path, ["a.tif", "b.png"])}
    finding = check_label_file_names(_recipe(loader), FILES, labels)
    assert finding.status == "FAIL"
    assert "1 of 2" in finding.detail
    assert "images/a.tif" in finding.detail


def test_the_image_folder_comes_from_the_recipe_sibling(tmp_path):
    loader = _loader(ann="${data.root}/annotations/train.json", img="${data.root}/pics")
    files = ["pics/a.png", "annotations/train.json"]
    labels = {"annotations/train.json": _coco(tmp_path, ["a.png"])}
    assert check_label_file_names(_recipe(loader), files, labels).status == "PASS"


def test_a_csv_list_is_checked_by_its_file_name_column(tmp_path):
    loader = _loader(csv="${data.root}/labels.csv")
    path = tmp_path / "labels.csv"
    path.write_text("File_Name,label\na.png,1\nc.png,0\n")
    finding = check_label_file_names(_recipe(loader), FILES, {"labels.csv": path})
    assert finding.status == "FAIL"
    assert "images/c.png" in finding.detail


@pytest.mark.parametrize(
    ("name", "text", "reason"),
    [
        ("labels.csv", "a,b\n1,2\n", "none of the columns"),
        ("annotations/train.json", "{}", "no COCO images list"),
        ("annotations/train.json", "{", "not valid JSON"),
    ],
)
def test_a_list_without_readable_names_blocks(tmp_path, name, text, reason):
    loader = _loader(x=f"${{data.root}}/{name}")
    path = tmp_path / "list"
    path.write_text(text)
    finding = check_label_file_names(_recipe(loader), FILES, {name: path})
    assert finding.status == "FAIL"
    assert reason in finding.detail
    assert "cannot be checked" in finding.detail
