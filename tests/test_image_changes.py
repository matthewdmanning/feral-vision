"""Contracts for recording and verifying changes to Dataset images."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from sightkit_learn.data import image_changes
from sightkit_learn.data.image_changes import (
    append_change_record,
    compute_dataset_id,
    derive_image_seed,
    describe_program_run,
    hash_dataset_files,
    read_change_records,
    verify_dataset_changes,
)


def _image(path: Path, gray: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 6), gray).save(path)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Write a Dataset with two images and one YOLO label file."""
    root = tmp_path / "dataset"
    _image(root / "images/a.png", 10)
    _image(root / "images/b.png", 20)
    (root / "annotations").mkdir()
    (root / "annotations/a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    return root


def _publish(root: Path) -> None:
    """Write the manifest that the publisher makes for these files."""
    files = {
        name: {"generation": 1, "sha256": digest}
        for name, digest in hash_dataset_files(root).items()
    }
    (root / "dataset-artifact.json").write_text(json.dumps({"files": files}))


def _record(root: Path) -> None:
    """Record the current files as the output of a program."""
    output = compute_dataset_id(hash_dataset_files(root))
    append_change_record(
        root, describe_program_run("pkg.run", {}, input_id=None, output_id=output)
    )


# --- Identity ---------------------------------------------------------------


def test_image_seed_depends_on_seed_and_path_only():
    choices = [(7, "a.png"), (7, "b.png"), (8, "a.png")]
    seeds = [derive_image_seed(*choice) for choice in choices]

    assert len(set(seeds)) == 3
    assert derive_image_seed(7, "a.png") == seeds[0]
    assert all(0 <= seed < 2**32 for seed in seeds)


def test_dataset_id_matches_the_published_manifest(root):
    local = compute_dataset_id(hash_dataset_files(root))
    _publish(root)

    listed = json.loads((root / "dataset-artifact.json").read_text())["files"]
    published = {name: entry["sha256"] for name, entry in listed.items()}
    assert compute_dataset_id(published) == local
    assert compute_dataset_id(hash_dataset_files(root)) == local


def test_file_hashes_follow_linked_folders(root, tmp_path):
    linked = tmp_path / "linked"
    linked.mkdir()
    for folder in ("images", "annotations"):
        (linked / folder).symlink_to(root / folder, target_is_directory=True)

    assert hash_dataset_files(linked) == hash_dataset_files(root)


# --- Records ----------------------------------------------------------------


def test_records_survive_reading_and_earlier_lines_stay_unchanged(root):
    first = describe_program_run("pkg.run", {"seed": 1, "é": [1.5]}, input_id=None)
    append_change_record(root, first)
    line = (root / "image-changes.jsonl").read_bytes()
    second = describe_program_run("pkg.next", {"seed": 2}, input_id="in")

    append_change_record(root, second)

    assert read_change_records(root) == [first, second]
    assert (root / "image-changes.jsonl").read_bytes().startswith(line)


def test_program_record_identifies_code_and_packages():
    record = describe_program_run("pkg.run", {}, input_id="in", output_id="out")

    assert {"albumentations", "pillow", "torchvision"} <= record.packages.keys()
    assert len(record.code_sha256) == 64
    assert (record.input_id, record.output_id) == ("in", "out")


def test_code_outside_a_checkout_has_no_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(image_changes, "_PACKAGE_ROOT", tmp_path)

    assert describe_program_run("pkg.run", {}, input_id=None).code_commit is None


@pytest.mark.parametrize("line", ['{"operation": "pkg.run"}', "[]", "not JSON"])
def test_a_broken_record_line_is_reported(root, line):
    _record(root)
    with (root / "image-changes.jsonl").open("a") as stream:
        stream.write(f"{line}\n")

    with pytest.raises(ValueError, match="image-changes.jsonl:2 is not a valid"):
        read_change_records(root)


# --- Verification -----------------------------------------------------------


def _change_image(root: Path) -> None:
    _image(root / "images/a.png", 1)


def _change_label(root: Path) -> None:
    (root / "annotations/a.txt").write_text("0 0.4 0.5 0.5 0.5\n")


def _add_image(root: Path) -> None:
    _image(root / "images/c.png", 1)


def _remove_image(root: Path) -> None:
    (root / "images/b.png").unlink()


@pytest.mark.parametrize("identify", [_record, _publish])
@pytest.mark.parametrize(
    "edit", [_change_image, _change_label, _add_image, _remove_image]
)
def test_hand_edit_is_rejected(root, identify, edit):
    """A record or a published manifest is enough to find any hand edit."""
    identify(root)
    assert verify_dataset_changes(root) is True

    edit(root)

    with pytest.raises(ValueError, match="without a record"):
        verify_dataset_changes(root)


def test_verification_is_unknown_without_records_or_manifest(root):
    assert verify_dataset_changes(root) is False
