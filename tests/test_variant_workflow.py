"""Verify that a mismatched Dataset becomes a registered, published Variant."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from sightkit_learn.data.image_measurements import read_image_measurements
from sightkit_learn.data.variant_workflow import (
    correct_and_register,
    register_with_script,
)

SEED = 11
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REGISTER_SCRIPT = REPOSITORY_ROOT / "feral-vision/scripts/data/register.sh"
SOURCE_URI = "test-storage://stand-in/data/raw/v1"
DETAILS = {"size_divisor": 32, "in_channels": 3}


def _source(root: Path, size: tuple[int, int] = (50, 70)) -> Path:
    rng = np.random.default_rng(SEED)
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir()
    image = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "images/a.png"), image)
    (root / "annotations/a.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    return root


class _Stand_ins:
    """Local stand-ins for DVC registration, publication, and MLflow."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.published_input: dict | None = None
        self.logged: dict | None = None

    def register(self, root: Path) -> None:
        self.calls.append("register")
        Path(f"{root}.dvc").write_text(
            yaml.safe_dump({"outs": [{"md5": "abc123.dir", "path": root.name}]})
        )

    def publish(self, root: Path, input_path: Path) -> str:
        self.calls.append("publish")
        self.published_input = json.loads(input_path.read_text())
        return "test-storage://stand-in/data/fixed/v1"

    def log_run(self, record: dict) -> None:
        self.calls.append("log")
        self.logged = record


def _run(tmp_path: Path, stand_ins: _Stand_ins, details=DETAILS, source=None):
    return correct_and_register(
        source_root=source or _source(tmp_path / "raw"),
        source_artifact_uri=SOURCE_URI,
        source_manifest={"dataset": "raw", "files": {"images/a.png": {}}},
        details=details,
        variant_root=tmp_path / "variant",
        input_path=tmp_path / "dataset-input.json",
        model_name="stand_in_model",
        name="corrected",
        seed=SEED,
        register=stand_ins.register,
        publish=stand_ins.publish,
        log_run=stand_ins.log_run,
    )


def test_mismatch_is_registered_before_it_is_published(tmp_path: Path) -> None:
    stand_ins = _Stand_ins()

    uri = _run(tmp_path, stand_ins)

    assert uri == "test-storage://stand-in/data/fixed/v1"
    assert stand_ins.calls == ["register", "publish", "log"]
    sizes = {(m.height, m.width) for m in read_image_measurements(tmp_path / "variant")}
    assert sizes == {(64, 96)}


def test_manifest_links_the_dvc_version_and_the_model_requirement(
    tmp_path: Path,
) -> None:
    stand_ins = _Stand_ins()
    _run(tmp_path, stand_ins)

    manifest = stand_ins.published_input
    assert manifest["dvc"] == {"md5": "abc123.dir"}
    assert manifest["source_artifact_uri"] == SOURCE_URI
    assert manifest["dataset"] == "raw"
    assert "files" not in manifest
    assert manifest["correction"]["seed"] == SEED
    assert manifest["correction"]["model"] == "stand_in_model"
    assert manifest["correction"]["mismatches"] == [
        {"rule": "size_divisor", "images": 1}
    ]
    assert stand_ins.logged["dvc"] == manifest["dvc"]
    assert stand_ins.logged["artifact_uri"] == "test-storage://stand-in/data/fixed/v1"


def test_fitting_dataset_is_left_alone(tmp_path: Path) -> None:
    stand_ins = _Stand_ins()

    assert _run(tmp_path, stand_ins, source=_source(tmp_path / "raw", (64, 96))) is None
    assert stand_ins.calls == []
    assert not (tmp_path / "variant").exists()


def test_unfixable_dataset_is_neither_registered_nor_published(
    tmp_path: Path,
) -> None:
    stand_ins = _Stand_ins()
    # A fixed 4-channel model cannot be reached: only 1 or 3 channels are corrected.
    with pytest.raises(ValueError, match="1 or 3"):
        _run(tmp_path, stand_ins, details={"in_channels": 4})

    assert stand_ins.calls == []


@pytest.mark.skipif(sys.platform != "linux", reason="runs only on Linux")
@pytest.mark.as_needed
def test_registration_with_real_dvc_restores_the_variant(tmp_path: Path) -> None:
    """Use a real DVC repository with a local remote; the user runs this one."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for command in (
        ["git", "init", "-q"],
        ["dvc", "init", "-q"],
        ["dvc", "remote", "add", "--default", "test", str(tmp_path / "remote")],
    ):
        subprocess.run(command, cwd=repo, check=True, capture_output=True, timeout=60)
    shutil.copyfile(REPOSITORY_ROOT / ".gitignore", repo / ".gitignore")
    stand_ins = _Stand_ins()
    variant = repo / "data/variant"
    variant.parent.mkdir()

    correct_and_register(
        source_root=_source(tmp_path / "raw"),
        source_artifact_uri=SOURCE_URI,
        source_manifest={"dataset": "raw"},
        details=DETAILS,
        variant_root=variant,
        input_path=tmp_path / "dataset-input.json",
        model_name="stand_in_model",
        name="corrected",
        seed=SEED,
        register=register_with_script(REGISTER_SCRIPT, repo),
        publish=stand_ins.publish,
        log_run=stand_ins.log_run,
    )

    record = yaml.safe_load((repo / "data/variant.dvc").read_text())
    assert stand_ins.published_input["dvc"]["md5"] == record["outs"][0]["md5"]
    shutil.rmtree(variant)
    subprocess.run(
        ["dvc", "checkout", "data/variant.dvc"], cwd=repo, check=True, timeout=60
    )
    assert (variant / "images/a.png").is_file()


def test_run_settings_point_at_the_new_artifact() -> None:
    from sightkit_learn.data.variant_workflow import run_settings_for_variant

    old = {
        "training_image": "image@sha256:abc",
        "dataset_artifact_prefix": "data/raw/v1",
        "dataset_manifest_generation": "5",
    }

    new = run_settings_for_variant(old, "data/fixed/v1", 99)

    assert new == {
        **old,
        "dataset_artifact_prefix": "data/fixed/v1",
        "dataset_manifest_generation": "99",
    }
    assert old["dataset_artifact_prefix"] == "data/raw/v1"
    with pytest.raises(KeyError):
        run_settings_for_variant({"training_image": "x"}, "data/fixed/v1", 1)


def test_only_a_configured_dataloader_reads_file_sizes() -> None:
    from omegaconf import OmegaConf

    from sightkit_learn.data.variant_workflow import loader_reads_file_sizes

    assert not loader_reads_file_sizes(
        OmegaConf.create({"train": {"dataloader": None}})
    )
    assert loader_reads_file_sizes(
        OmegaConf.create({"train": {"dataloader": {"_target_": "x.y"}}})
    )
