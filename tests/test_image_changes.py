"""Contracts for recording and checking changes to Dataset images."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from sightkit_learn.data import image_changes
from sightkit_learn.data.image_changes import (
    EditRecord,
    OriginRecord,
    append_change,
    check_changes,
    dataset_id,
    hash_files,
    image_seed,
    main,
    program_record,
    read_changes,
    record_edit,
)


def _image(path: Path, gray: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 6), gray).save(path)
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Write a Dataset with two images and one YOLO label file."""
    root = tmp_path / "dataset"
    _image(root / "images/a.png", 10)
    _image(root / "images/b.png", 20)
    (root / "annotations").mkdir()
    (root / "annotations/a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    return root


@pytest.fixture
def edited(tmp_path: Path) -> Path:
    return _image(tmp_path / "edited.png", 99)


def _publish(root: Path) -> None:
    """Write the manifest that the publisher makes for these files."""
    files = {
        name: {"generation": 1, "sha256": h} for name, h in hash_files(root).items()
    }
    (root / "dataset-artifact.json").write_text(json.dumps({"files": files}))


# --- Identity ---------------------------------------------------------------


def test_image_seed_depends_on_seed_and_path_only():
    seeds = [image_seed(7, "a.png"), image_seed(7, "b.png"), image_seed(8, "a.png")]

    assert len(set(seeds)) == 3
    assert image_seed(7, "a.png") == seeds[0]
    assert all(0 <= seed < 2**32 for seed in seeds)


def test_dataset_id_matches_the_published_manifest(root):
    local = dataset_id(hash_files(root))
    _publish(root)

    listed = json.loads((root / "dataset-artifact.json").read_text())["files"]
    assert dataset_id({name: e["sha256"] for name, e in listed.items()}) == local
    assert dataset_id(hash_files(root)) == local


def test_hash_files_follows_linked_folders(root, tmp_path):
    linked = tmp_path / "linked"
    linked.mkdir()
    for folder in ("images", "annotations"):
        (linked / folder).symlink_to(root / folder, target_is_directory=True)

    assert hash_files(linked) == hash_files(root)


# --- Records ----------------------------------------------------------------


def test_records_survive_reading_and_earlier_lines_stay_unchanged(root, edited):
    program = program_record("pkg.run", {"seed": 1, "é": [1.5]}, input_id=None)
    append_change(root, program)
    first = (root / "image-changes.jsonl").read_bytes()

    edit = record_edit(root, "images/a.png", edited, [{"op": "fill", "value": 99}])

    assert read_changes(root) == [program, edit]
    assert (root / "image-changes.jsonl").read_bytes().startswith(first)


def test_program_record_identifies_code_and_packages():
    record = program_record("pkg.run", {}, input_id="in", output_id="out")

    assert {"albumentations", "pillow", "torchvision"} <= record.packages.keys()
    assert len(record.code_sha256) == 64
    assert (record.input_id, record.output_id) == ("in", "out")


def test_code_outside_a_checkout_has_no_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(image_changes, "_PACKAGE_ROOT", tmp_path)

    assert program_record("pkg.run", {}, input_id=None).code_commit is None


def test_first_record_must_not_be_an_edit(root):
    with pytest.raises(ValueError, match="must start with"):
        append_change(root, EditRecord("images/a.png", "1", "2", "originals/1.png", []))


def test_a_broken_record_line_is_reported(root):
    append_change(root, OriginRecord("x"))
    with (root / "image-changes.jsonl").open("a") as stream:
        stream.write('{"kind": "unknown"}\n')

    with pytest.raises(ValueError, match="image-changes.jsonl:2 is not a valid"):
        read_changes(root)


# --- Edits ------------------------------------------------------------------


def test_edit_keeps_the_original_and_restores_the_dataset(root, edited):
    origin = dataset_id(hash_files(root))
    before = (root / "images/a.png").read_bytes()

    record = record_edit(root, "images/a.png", edited)

    assert (root / "images/a.png").read_bytes() == edited.read_bytes()
    assert (root / record.original).read_bytes() == before
    assert record.input_sha256 == hashlib.sha256(before).hexdigest()
    assert read_changes(root) == [OriginRecord(origin), record]
    assert check_changes(root) is True
    (root / "images/a.png").write_bytes((root / record.original).read_bytes())
    assert dataset_id(hash_files(root)) == origin


def test_repeated_edits_and_edits_after_a_program_are_verified(root, edited, tmp_path):
    output = dataset_id(hash_files(root))
    append_change(root, program_record("run", {}, input_id=None, output_id=output))

    record_edit(root, "images/a.png", edited)
    record_edit(root, "images/a.png", _image(tmp_path / "again.png", 50))
    record_edit(root, "images/b.png", edited)

    assert check_changes(root) is True


@pytest.mark.parametrize("changed", ["images/a.png", "images/b.png"])
def test_unrecorded_change_is_found(root, edited, changed):
    record_edit(root, "images/a.png", edited)
    _image(root / changed, 1)

    with pytest.raises(ValueError, match="change without a record"):
        check_changes(root)


def test_missing_original_is_found(root, edited):
    record = record_edit(root, "images/a.png", edited)
    (root / record.original).unlink()

    with pytest.raises(ValueError, match="is not the original of images/a.png"):
        check_changes(root)


def test_without_records_the_manifest_decides(root, edited):
    assert check_changes(root) is False
    _publish(root)
    assert check_changes(root) is True

    _image(root / "images/b.png", 1)

    with pytest.raises(ValueError, match="without a record, such as images/b.png"):
        check_changes(root)
    with pytest.raises(ValueError, match="without a record, such as images/b.png"):
        record_edit(root, "images/a.png", edited)
    assert read_changes(root) == []


@pytest.mark.parametrize(
    ("path", "suffix", "match"),
    [
        ("../a.png", ".png", "inside images/"),
        ("originals/a.png", ".png", "inside images/"),
        ("images/a.png", ".jpg", "same file type"),
    ],
)
def test_edit_rejects_unsafe_paths_and_other_file_types(
    root, tmp_path, path, suffix, match
):
    with pytest.raises(ValueError, match=match):
        record_edit(root, path, _image(tmp_path / f"new{suffix}", 3))


def test_edit_without_a_change_is_rejected(root):
    with pytest.raises(ValueError, match="same content"):
        record_edit(root, "images/a.png", root / "images/a.png")


# --- Commands ---------------------------------------------------------------


def test_record_command_needs_a_decision_about_annotations(root, edited, capsys):
    before = hash_files(root)

    assert main(["record", str(root), "images/a.png", str(edited)]) == 1

    assert "annotations/a.txt" in capsys.readouterr().err
    assert hash_files(root) == before


def test_record_command_records_image_and_annotation(root, edited, tmp_path, capsys):
    label = tmp_path / "new.txt"
    label.write_text("0 0.4 0.5 0.5 0.5\n")
    steps = tmp_path / "steps.json"
    steps.write_text('[{"op": "shift", "x": -1}]')

    command = ["record", str(root), "images/a.png", str(edited)]
    assert main([*command, "--annotation", str(label), "--steps", str(steps)]) == 0

    _, image, annotation = read_changes(root)
    assert (image.path, annotation.path) == ("images/a.png", "annotations/a.txt")
    assert image.steps == [{"op": "shift", "x": -1}]
    assert main(["check", str(root)]) == 0
    assert "verified" in capsys.readouterr().out


def test_record_command_changes_nothing_when_the_annotation_is_wrong(root, edited):
    before = hash_files(root)
    same = root / "annotations/a.txt"

    command = ["record", str(root), "images/a.png", str(edited)]
    assert main([*command, "--annotation", str(same)]) == 1

    assert hash_files(root) == before
    assert read_changes(root) == []


def test_check_command_reports_unknown_and_failure(root, edited, capsys):
    assert main(["check", str(root)]) == 0
    assert "unknown" in capsys.readouterr().out

    record_edit(root, "images/a.png", edited)
    _image(root / "images/a.png", 1)

    assert main(["check", str(root)]) == 1
    assert "images/a.png has a change without a record" in capsys.readouterr().err
