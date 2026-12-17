"""Cloud Storage prefixes share their names with Hydra configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from sightkit_learn import storage_layout

CONF = Path(__file__).resolve().parents[1] / "feral-vision" / "conf"


def test_prefixes_use_hydra_group_and_config_names() -> None:
    """Each prefix starts with a config group folder and a config file name."""
    assert storage_layout.acquisition_source_prefix("atrw_reid_train") == (
        "acquisition/atrw_reid_train"
    )
    assert storage_layout.dataset_artifact_prefix("atrw_reid", "v1") == (
        "data/atrw_reid/v1"
    )
    assert storage_layout.model_checkpoint_name("yolo11n_cls", "yolo11n-cls.pt") == (
        "model/yolo11n_cls/yolo11n-cls.pt"
    )
    assert storage_layout.run_prefix(
        "detection", "data/coco_animals_augmented/v1", "run-20260921-abc"
    ) == ("runs/detection/data/coco_animals_augmented/v1/run-20260921-abc")


def test_run_prefix_separates_datasets_for_one_recipe() -> None:
    """One recipe trained on two datasets, or two versions, gets two folders."""
    prefixes = {
        storage_layout.run_prefix("atrw_reid", dataset, "run-1")
        for dataset in ("data/atrw_reid/v1", "data/atrw_reid/v2", "data/other/v1")
    }
    assert len(prefixes) == 3


def test_run_prefix_accepts_earlier_dataset_prefixes() -> None:
    """Runs on an earlier datasets/ prefix keep that whole path."""
    assert storage_layout.run_prefix(
        "detection", "/datasets/coco/train2017/variant-a/", "run-1"
    ) == ("runs/detection/datasets/coco/train2017/variant-a/run-1")


@pytest.mark.parametrize(
    "dataset",
    ["", "data/atrw_reid", "datasets", "models/x", "datasets/../up", "data/a b/v1"],
)
def test_run_prefix_rejects_other_dataset_prefixes(dataset: str) -> None:
    """A run path names a Dataset Artifact prefix, nothing else."""
    with pytest.raises(ValueError):
        storage_layout.run_prefix("detection", dataset, "run-1")


def test_layout_groups_are_hydra_config_groups() -> None:
    """A folder named after a config group always has that group in conf/."""
    for group in (
        storage_layout.ACQUISITION_GROUP,
        storage_layout.DATA_GROUP,
        storage_layout.MODEL_GROUP,
        storage_layout.RUNS_GROUP,
    ):
        assert (CONF / group).is_dir(), group


def test_parse_dataset_artifact_prefix_reads_config_and_version() -> None:
    """Surrounding slashes are ignored; the parts are returned in order."""
    assert storage_layout.parse_dataset_artifact_prefix("/data/atrw_reid/v1/") == (
        "atrw_reid",
        "v1",
    )


@pytest.mark.parametrize(
    "prefix",
    [
        "datasets/coco/train2017/variant-a",
        "data/atrw_reid",
        "data/atrw_reid/v1/extra",
        "data/../v1",
        "data/coco_train2017 weighted/v1",
    ],
)
def test_parse_dataset_artifact_prefix_rejects_other_shapes(prefix: str) -> None:
    """Only data/<data config name>/<version> names a new Dataset Artifact."""
    with pytest.raises(ValueError):
        storage_layout.parse_dataset_artifact_prefix(prefix)


@pytest.mark.parametrize("name", ["", "../up", "has space", "a/b", "-dash"])
def test_names_must_be_one_folder(name: str) -> None:
    """A config name or version is exactly one safe folder name."""
    with pytest.raises(ValueError):
        storage_layout.run_prefix(name, "data/atrw_reid/v1", "run-1")
