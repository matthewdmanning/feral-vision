"""Contracts for the general Data workflow that acquires a Dataset from sources."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
from functools import partial
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from hydra import compose, initialize
from omegaconf import OmegaConf

from scripts import acquire as acquire_script
from sightkit_learn import google_cloud
from sightkit_learn.config.store import register_configs
from sightkit_learn.data.acquisition import (
    acquire,
    acquisition_plan,
    class_directories,
    source_scheme,
    unpack_source,
)

register_configs()

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------

_LABELS = "7,a.jpg\n7,b.jpg\n12,c.jpg\n"


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def _tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return path


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return path


class _Response(io.BytesIO):
    """Context-managed HTTP response carrying an in-memory payload."""


def _refuse(*args, **kwargs):
    raise AssertionError("no source may be fetched")


@pytest.fixture
def archives(tmp_path):
    """A tar.gz of images (one unlisted) and a zip holding the label list."""
    images = _tar(
        tmp_path / "images.tar.gz",
        {
            "./train/a.jpg": b"a",
            "./train/b.jpg": b"b",
            "./train/c.jpg": b"c",
            "./train/unlisted.jpg": b"u",
            "./train/LICENSE": b"license",
        },
    )
    labels = _zip(
        tmp_path / "labels.zip", {"list.csv": _LABELS.encode(), "README.md": b"r"}
    )
    return {
        "images": {"uri": str(images), "md5": _md5(images)},
        "labels": {"uri": images.with_name("labels.zip").as_uri(), "md5": _md5(labels)},
    }


@pytest.fixture
def converter():
    return partial(
        class_directories, images="images", labels="labels", label_list="list.csv"
    )


def _acquire(sources, converter, workspace, **kwargs):
    return acquire(
        name="fixture",
        license="CC0",
        sources=sources,
        converter=converter,
        workspace=workspace,
        timeout=1.0,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


def test_acquire_writes_class_directories_annotations_and_record(
    archives, converter, tmp_path
):
    workspace = tmp_path / "workspace"

    payload = _acquire(archives, converter, workspace)

    assert payload == workspace / "payload"
    files = sorted(p.relative_to(payload).as_posix() for p in payload.rglob("*.jpg"))
    assert files == ["images/007/a.jpg", "images/007/b.jpg", "images/012/c.jpg"]
    assert (payload / "images" / "012" / "c.jpg").read_bytes() == b"c"
    assert sorted(p.name for p in (payload / "annotations").iterdir()) == [
        "README.md",
        "list.csv",
    ]
    record = json.loads((workspace / "dataset-input.json").read_text())
    assert record["provenance"] == {
        "classes": 2,
        "listed_images": 3,
        "unlisted_images_excluded": 1,
        "min_images_per_class": 1,
        "max_images_per_class": 2,
    }
    assert record["source"]["images"]["md5"] == archives["images"]["md5"]
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".acquire-")] == []


def test_complete_workspace_is_a_noop_without_fetching(archives, converter, tmp_path):
    workspace = tmp_path / "workspace"
    _acquire(archives, converter, workspace)
    remote = {"images": {"uri": "https://example.invalid/i.tgz", "md5": "0" * 32}}

    payload = _acquire(remote, converter, workspace, opener=_refuse)

    assert payload == workspace / "payload"


def test_incomplete_workspace_is_refused(archives, converter, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(FileExistsError):
        _acquire(archives, converter, workspace)


def test_checksum_mismatch_leaves_no_workspace(archives, converter, tmp_path):
    archives["labels"]["md5"] = "0" * 32
    workspace = tmp_path / "workspace"

    with pytest.raises(ValueError, match="Checksum mismatch"):
        _acquire(archives, converter, workspace)

    assert not workspace.exists()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".acquire-")] == []


def test_missing_listed_image_is_reported(archives, converter, tmp_path):
    labels = _zip(
        tmp_path / "extra.zip", {"list.csv": f"{_LABELS}12,absent.jpg\n".encode()}
    )
    archives["labels"] = {"uri": str(labels), "md5": _md5(labels)}

    with pytest.raises(FileNotFoundError, match="1 listed images .* absent.jpg"):
        _acquire(archives, converter, tmp_path / "workspace")


def test_missing_label_list_is_reported(archives, converter, tmp_path):
    converter.keywords["label_list"] = "missing.csv"

    with pytest.raises(FileNotFoundError, match="Label list not found"):
        _acquire(archives, converter, tmp_path / "workspace")


def test_http_and_gcs_sources_are_fetched_through_their_clients(
    tmp_path, converter, monkeypatch
):
    labels = _tar(tmp_path / "labels.tgz", {"list.csv": b"1,a.jpg\n"})
    images = _zip(tmp_path / "images.zip", {"a.jpg": b"a"})
    opener = create_autospec(
        lambda url, timeout: None, return_value=_Response(labels.read_bytes())
    )

    def download(storage, uri, path):
        path.write_bytes(images.read_bytes())
        return path

    download_object = create_autospec(
        google_cloud.download_object, side_effect=download
    )
    monkeypatch.setattr(google_cloud, "download_object", download_object)
    storage = object()
    sources = {
        "images": {"uri": "gs://bucket/data/images.zip", "md5": _md5(images)},
        "labels": {"uri": "https://example.invalid/labels.tgz", "md5": _md5(labels)},
    }

    payload = _acquire(
        sources, converter, tmp_path / "workspace", opener=opener, storage=storage
    )

    opener.assert_called_once_with("https://example.invalid/labels.tgz", timeout=1.0)
    assert download_object.call_args.args[:2] == (
        storage,
        "gs://bucket/data/images.zip",
    )
    assert (payload / "images" / "001" / "a.jpg").read_bytes() == b"a"


# ---------------------------------------------------------------------------
# Unpacking untrusted archives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pack", [_tar, _zip], ids=["tar", "zip"])
def test_unpack_rejects_parent_traversal(tmp_path, pack):
    archive = pack(tmp_path / "bad.archive", {"../escape.txt": b"x"})

    with pytest.raises((ValueError, tarfile.FilterError)):
        unpack_source(archive, tmp_path / "out")

    assert not (tmp_path / "escape.txt").exists()


def test_unpack_tar_keeps_absolute_members_inside_destination(tmp_path):
    """Python's tar ``data`` filter strips the leading slash instead of failing."""
    out = tmp_path / "out"

    unpack_source(_tar(tmp_path / "abs.tgz", {"/abs.txt": b"x"}), out)

    assert [p.relative_to(tmp_path) for p in tmp_path.rglob("abs.txt")] == [
        Path("out/abs.txt")
    ]


def test_unpack_zip_rejects_absolute_members(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        unpack_source(_zip(tmp_path / "abs.zip", {"/abs.txt": b"x"}), tmp_path / "out")

    assert list(tmp_path.rglob("abs.txt")) == []


def test_unpack_decompresses_single_gzip_file_and_keeps_plain_files(tmp_path):
    import gzip

    compressed = tmp_path / "list.csv.gz"
    compressed.write_bytes(gzip.compress(b"1,a.jpg\n"))
    plain = tmp_path / "notes.txt"
    plain.write_text("n")

    assert (unpack_source(compressed, tmp_path / "gz") / "list.csv").read_bytes() == (
        b"1,a.jpg\n"
    )
    assert (unpack_source(plain, tmp_path / "plain") / "notes.txt").read_text() == "n"


@pytest.mark.parametrize(
    ("uri", "scheme"),
    [
        ("gs://bucket/a.tgz", "gs"),
        ("https://host/a.zip", "http"),
        ("file:///data/a.tar", "file"),
        ("data/a.tar", "file"),
    ],
)
def test_source_scheme_selects_the_fetch_method(uri, scheme):
    assert source_scheme(uri) == scheme


def test_unsupported_scheme_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        source_scheme("ftp://host/a.tgz")


@pytest.mark.parametrize("row", ["1,../a.jpg", "1,dir/a.jpg", "../x,a.jpg"])
def test_label_list_rejects_paths(tmp_path, row):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"a")
    (tmp_path / "labels" / "list.csv").write_text(row + "\n")
    sources = {"images": tmp_path / "images", "labels": tmp_path / "labels"}

    with pytest.raises(ValueError, match="plain file name|valid directory name"):
        class_directories(
            sources,
            tmp_path / "payload",
            images="images",
            labels="labels",
            label_list="list.csv",
        )


# ---------------------------------------------------------------------------
# Hydra configuration
# ---------------------------------------------------------------------------


def _compose(name: str, overrides: list[str] | None = None):
    with initialize(version_base=None, config_path="../feral-vision/conf"):
        return compose(config_name=f"acquisition/{name}", overrides=overrides or [])


@pytest.mark.parametrize(
    "name",
    sorted(
        path.stem
        for path in (
            Path(__file__).resolve().parents[1]
            / "feral-vision"
            / "conf"
            / "acquisition"
        ).glob("*.yaml")
    ),
)
def test_acquisition_config_pins_every_source(name):
    cfg = _compose(name).acquisition

    assert cfg.sources
    for source in cfg.sources.values():
        source_scheme(source.uri)
        assert len(source.md5) == 32
        assert source.md5 == source.md5.lower()
    assert cfg.converter._partial_ is True


def test_atrw_example_is_a_dry_run_that_touches_nothing(tmp_path, capsys):
    workspace = tmp_path / "atrw"
    cfg = _compose("atrw_reid_train", [f"acquisition.workspace={workspace}"])

    plan = acquire_script.run(cfg.acquisition)

    assert plan["workspace_state"] == "absent"
    assert {key: s["fetch"] for key, s in plan["sources"].items()} == {
        "images": "gs",
        "labels": "gs",
    }
    assert json.loads(capsys.readouterr().out) == plan
    assert list(tmp_path.iterdir()) == []


def test_acquisition_schema_rejects_unknown_keys():
    from hydra.errors import ConfigCompositionException

    with pytest.raises(ConfigCompositionException):
        _compose("atrw_reid_train", ["acquisition.unknown=1"])


def test_plan_reports_a_blocked_workspace(tmp_path):
    (tmp_path / "ws").mkdir()
    sources = OmegaConf.create({"a": {"uri": "gs://b/a.tgz", "md5": "0" * 32}})

    plan = acquisition_plan(name="n", sources=sources, workspace=tmp_path / "ws")

    assert plan["workspace_state"] == "blocked"
