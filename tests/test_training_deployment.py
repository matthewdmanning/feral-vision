"""Regression tests for the deliberately singular GPU training deployment path."""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import googleapiclient.discovery_cache
import pytest
from googleapiclient.http import HttpMockSequence
from hydra import compose, initialize_config_dir

from sightkit_learn.config.store import register_configs
from sightkit_learn.google_cloud import create_service

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPOSITORY_ROOT / "feral-vision"


def test_preflight_command_redacts_bucket_and_keeps_stderr() -> None:
    """Use this function to guard preflight command logging of backend secrets.

    Notes
    -----
    No inputs; exercises Reporter with a mocked subprocess result.
    """
    namespace = runpy.run_path(str(ROOT / "terraform" / "preflight" / "preflight.py"))
    reporter = namespace["Reporter"]()
    reporter.secrets = ("private-test-bucket", "private-output-bucket")
    completed = subprocess.CompletedProcess(
        [], 1, stdout="Initializing backend", stderr="private-test-bucket: denied"
    )
    with patch.object(subprocess, "run", autospec=True, return_value=completed):
        reporter.command(
            "CHECK",
            "init",
            ["terraform", "-backend-config=bucket=private-test-bucket"],
            required=False,
        )
    result = reporter.results[-1]
    assert "Initializing backend" in result.detail
    assert "<redacted>: denied" in result.detail
    assert "private-test-bucket" not in str(result)
    with tempfile.TemporaryDirectory() as report_dir:
        reporter.write(
            Path(report_dir),
            {
                "dataset_uri": "gs://private-test-bucket/data",
                "artifact_uri": "gs://private-output-bucket/runs/detection",
            },
        )
        report = (Path(report_dir) / "preflight-report.json").read_text()
        assert "private-test-bucket" not in report
        assert "gs://<redacted>/data" in report
        assert "private-output-bucket" not in report


def test_only_one_gpu_training_dockerfile_exists() -> None:
    dockerfiles = sorted(ROOT.glob("deploy/**/Dockerfile.gcp"))
    assert dockerfiles == [ROOT / "deploy" / "Dockerfile.gcp"]


def test_only_one_container_training_entrypoint_exists() -> None:
    entrypoints = sorted((ROOT / "scripts" / "runs").glob("*container_train*.sh"))
    assert entrypoints == [ROOT / "scripts" / "runs" / "container_train.sh"]


def test_training_image_matches_locked_torch_cuda_generation() -> None:
    dockerfile = (ROOT / "deploy" / "Dockerfile.gcp").read_text()
    lockfile = (REPOSITORY_ROOT / "uv.lock").read_text()

    # PyTorch 2.12.1 in this lock uses CUDA 13 user-space dependencies. Keep
    # the container's NVIDIA CUDA major aligned so an environment update cannot
    # silently reintroduce the old CUDA-12/CUDA-13 split.
    assert 'name = "torch"\nversion = "2.12.1"' in lockfile
    assert 'name = "nvidia-cudnn-cu13"' in lockfile
    assert "nvidia/cuda:13.0.0-base-ubuntu24.04@sha256:" in dockerfile


def test_training_image_is_reproducible_and_smoke_checked() -> None:
    dockerfile = (ROOT / "deploy" / "Dockerfile.gcp").read_text()
    cloudbuild = (ROOT / "deploy" / "cloudbuild.training-image.yaml").read_text()

    assert "nvidia/cuda:13.0.0-base-ubuntu24.04@sha256:" in dockerfile
    assert "ghcr.io/astral-sh/uv:0.12.18@sha256:" in dockerfile
    assert "uv sync --frozen --no-dev --no-editable" in dockerfile
    assert (
        'ENTRYPOINT ["bash", "/workspace/feral-vision/scripts/runs/container_train.sh"]'
        in dockerfile
    )

    cache = cloudbuild.index("id: pull-build-cache")
    build = cloudbuild.index("id: build-training-image")
    verify = cloudbuild.index("id: verify-training-image")
    push = cloudbuild.index("id: push-training-image")
    assert cache < build < verify < push


def test_training_image_reuses_dependency_layer_across_builds() -> None:
    dockerfile = (ROOT / "deploy" / "Dockerfile.gcp").read_text()
    cloudbuild = (ROOT / "deploy" / "cloudbuild.training-image.yaml").read_text()

    # Locked dependencies install before any source copy, so a source-only
    # change does not rebuild the torch/CUDA layer.
    dependencies = dockerfile.index("uv sync --frozen --no-dev --no-install-workspace")
    assert dependencies < dockerfile.index("COPY src/")
    assert "- --cache-from\n      - ${_CACHE_IMAGE}" in cloudbuild
    assert "BUILDKIT_INLINE_CACHE=1" in cloudbuild
    assert 'docker push "${_CACHE_IMAGE}"' in cloudbuild


def _listing_http(*pages: list[dict[str, str]]) -> HttpMockSequence:
    """Serve the Cloud Storage discovery document, then one object listing per page."""
    documents = Path(googleapiclient.discovery_cache.__file__).parent / "documents"
    replies = [(documents / "storage.v1.json").read_text()]
    replies += [json.dumps({"items": items}) for items in pages]
    return HttpMockSequence([({"status": "200"}, reply) for reply in replies])


def _startup() -> str:
    return (
        ROOT
        / "terraform"
        / "runs"
        / "training_vm"
        / "templates"
        / "trainer_startup.sh.tftpl"
    ).read_text()


def test_vm_host_helper_uploads_with_a_metadata_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Run the startup's stdlib-only host helper with a fake network."""
    import io
    import urllib.request

    helper = _startup().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    script = tmp_path / "host_google.py"
    script.write_text(helper)
    evidence = tmp_path / "training-evidence.json"
    evidence.write_text("{}")
    requests: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        requests.append(request)
        if "metadata.google.internal" in request.full_url:
            return io.BytesIO(json.dumps({"access_token": "fixture-token"}).encode())
        return io.BytesIO(b"{}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        "sys.argv",
        ["-", "upload", str(evidence), "gs://bucket/runs/detection/r1/e.json"],
    )
    runpy.run_path(str(script), run_name="__main__")

    metadata, upload = requests
    assert metadata.get_header("Metadata-flavor") == "Google"
    assert upload.full_url == (
        "https://storage.googleapis.com/upload/storage/v1/b/bucket/o"
        "?uploadType=media&name=runs%2Fdetection%2Fr1%2Fe.json"
    )
    assert upload.get_header("Authorization") == "Bearer fixture-token"
    assert upload.data == b"{}"


@pytest.mark.parametrize(
    "preflight",
    [
        ROOT / "terraform" / "preflight" / "preflight.py",
        REPOSITORY_ROOT
        / "src"
        / "templates"
        / "terraform"
        / "preflight"
        / "preflight.py",
    ],
)
def test_preflight_blocks_a_reused_run_id(preflight: Path) -> None:
    """Use this function to guard against a second run writing into a used run folder.

    Parameters
    ----------
    preflight : Path
        Preflight script under test (repository and starter template copies).
    """
    namespace = runpy.run_path(str(preflight))
    facts = {"run_id": "run-1", "artifact_prefix": "gs://out/runs"}

    def check(*pages: list[dict[str, str]]) -> HttpMockSequence:
        """Run the check on real API clients and return the HTTP mock."""
        http = _listing_http(*pages)
        # run_path returns a copy; patch the globals the functions actually read.
        with patch.dict(
            namespace["_run_id_unused"].__globals__,
            {"create_service": lambda api, v: create_service(api, v, http=http)},
        ):
            namespace["_run_id_unused"](facts, namespace["Reporter"]())
        return http

    listings = [
        parse_qs(urlsplit(request[0]).query)
        for request in check([], [], []).request_sequence[1:]
    ]
    assert [(query["prefix"], query["matchGlob"]) for query in listings] == [
        (["runs/"], ["runs/*/data/*/*/run-1/**"]),
        (["runs/"], ["runs/*/datasets/*/*/*/run-1/**"]),
        (["runs/"], ["runs/*/run-1/**"]),
    ]

    for used in (
        [[{"name": "runs/detection/data/a/v1/run-1/x"}], [], []],
        [[], [{"name": "runs/detection/datasets/s/t/a/run-1/x"}], []],
        [[], [], [{"name": "runs/detection/run-1/x"}]],
    ):
        with pytest.raises(namespace["PreflightFailure"]):
            check(*used)


def _check_payload_generation(tree: Path, generation: str) -> list[str]:
    """Run preflight's payload check on one stored image; return its statuses."""
    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    check = namespace["_dataset_payload_checks"]
    manifest = {"files": {"images/001/a.jpg": {"generation": 5, "sha256": "0"}}}
    # The JSON API returns generations as strings and lists folder placeholders.
    listed = [
        {"name": "data/x/v1/payload/images/", "generation": "1"},
        {"name": "data/x/v1/payload/images/001/a.jpg", "generation": generation},
    ]
    reporter = namespace["Reporter"]()
    storage = create_service("storage", "v1", http=_listing_http(listed))
    check(storage, "gs://bucket/data/x/v1", manifest, reporter)
    return [result.status for result in reporter.results]


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
def test_preflight_accepts_a_payload_that_matches_the_manifest(tree: Path) -> None:
    assert _check_payload_generation(tree, "5") == ["PASS", "PASS"]


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
def test_preflight_blocks_a_replaced_payload_file(tree: Path) -> None:
    # Each run_path call defines its own PreflightFailure, a RuntimeError.
    with pytest.raises(RuntimeError, match="was replaced"):
        _check_payload_generation(tree, "6")


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
def test_preflight_takes_the_recipe_from_the_hydra_runs_folder(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preflight accepts every recipe in conf/runs, no other name, and no default."""
    path = tree / "terraform" / "preflight" / "preflight.py"
    parse_args = runpy.run_path(str(path))["parse_args"]

    for recipe in (tree / "conf" / "runs").glob("*.yaml"):
        monkeypatch.setattr("sys.argv", [str(path), "--config-name", recipe.stem])
        assert parse_args().config_name == recipe.stem

    for arguments in (
        ["--config-name", "runs/detection"],
        ["--config-name", "detecton"],
        [],
    ):
        monkeypatch.setattr("sys.argv", [str(path), *arguments])
        with pytest.raises(SystemExit):
            parse_args()
        assert "--config-name" in capsys.readouterr().err


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
def test_preflight_requires_every_recipe_to_fit_its_model(
    tree: Path, tmp_path: Path
) -> None:
    """No shipped recipe is blocked; a missing channel count or a wrong size is blocked."""
    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    check = namespace["_recipe_checks"]

    for recipe in (tree / "conf" / "runs").glob("*.yaml"):
        reporter = namespace["Reporter"]()
        check(tree, recipe.stem, reporter)
        assert "FAIL" not in {result.status for result in reporter.results}
        assert [result.name for result in reporter.results] == [
            "image_channels_declared",
            "model_task",
            "model_classes",
            "image_size",
        ]

    shutil.copytree(tree / "conf", tmp_path / "conf")
    model = tmp_path / "conf" / "model" / "yolo11n_binary.yaml"
    model.write_text(model.read_text().replace("  in_channels: 3\n", ""))
    reporter = namespace["Reporter"]()
    with pytest.raises(namespace["PreflightFailure"], match="in_channels is not set"):
        check(tmp_path, "detection", reporter)
    assert [result.status for result in reporter.results] == ["FAIL"]

    shutil.copytree(tree / "conf", tmp_path / "conf", dirs_exist_ok=True)
    data = tmp_path / "conf" / "data" / "coco_animals_augmented.yaml"
    data.write_text(data.read_text().replace("image_size: 640", "image_size: 641"))
    with pytest.raises(namespace["PreflightFailure"], match="image_size failed"):
        check(tmp_path, "detection", namespace["Reporter"]())


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
@pytest.mark.parametrize(
    ("overrides", "annotations", "status", "detail"),
    [
        ([], ["a.txt", "b.txt", "names.yaml", "names.txt"], "PASS", "no image"),
        ([], ["a.txt", "a.png"], "WARN", "reads only BBoxAnnotation"),
        ([], ["a.txt", "a.png", "a.jpg"], "WARN", "reads only BBoxAnnotation"),
        (
            ["train.task=semantic_segmentation"],
            ["a.png", "a.jpg"],
            "FAIL",
            "cannot choose",
        ),
        (["train.task=pose"], ["a.txt", "a.png"], "WARN", "reads all of them"),
        (
            ["train.dataloader={_target_: torch.utils.data.DataLoader}"],
            ["a.png", "a.jpg"],
            "WARN",
            "train.dataloader must choose",
        ),
    ],
)
def test_preflight_checks_images_with_several_annotations(
    tree: Path, overrides: list[str], annotations: list[str], status: str, detail: str
) -> None:
    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    register_configs()
    with initialize_config_dir(version_base=None, config_dir=str(tree / "conf")):
        cfg = compose(config_name="runs/detection", overrides=overrides)
    files = ["images/a.jpg", "images/b.jpg", *(f"annotations/{n}" for n in annotations)]
    reporter = namespace["Reporter"]()

    blocked = pytest.raises(namespace["PreflightFailure"])
    with blocked if status == "FAIL" else nullcontext():
        namespace["_annotation_checks"](cfg, files, reporter)

    [result] = reporter.results
    assert result.status == status
    assert detail in result.detail


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
@pytest.mark.parametrize(
    ("label", "names", "statuses"),
    [
        ("a.txt", "names: [cat, not-cat]", ["PASS"] * 6),
        ("a.txt", "names: [cat]", ["PASS", "PASS", "PASS", "FAIL"]),
        ("a.png", "names: [cat, not-cat]", ["PASS", "PASS", "FAIL"]),
        ("a.txt", None, ["PASS", "PASS", "WARN", "PASS", "PASS"]),
    ],
)
def test_preflight_compares_the_dataset_with_the_recipe(
    tree: Path, tmp_path: Path, label: str, names: str | None, statuses: list[str]
) -> None:
    """The class names come from the generation that the manifest pins."""
    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    register_configs()
    with initialize_config_dir(version_base=None, config_dir=str(tree / "conf")):
        cfg = compose(config_name="runs/detection")
    files = {f: {"generation": 7} for f in ("images/a.jpg", f"annotations/{label}")}
    documents = Path(googleapiclient.discovery_cache.__file__).parent / "documents"
    replies = [({"status": "200"}, (documents / "storage.v1.json").read_text())]
    if names is not None:
        files["annotations/names.yaml"] = {"generation": 9}
        length = str(len(names))
        replies.append(({"status": "200", "content-length": length}, names))
    box = "0 0.5 0.5 0.2 0.2"
    replies.append(({"status": "200", "content-length": str(len(box))}, box))
    http = HttpMockSequence(replies)
    storage = create_service("storage", "v1", http=http)
    reporter = namespace["Reporter"]()

    blocked = pytest.raises(namespace["PreflightFailure"])
    with blocked if "FAIL" in statuses else nullcontext():
        namespace["_dataset_fit_checks"](
            storage, "gs://bucket/data/d/v1", cfg, files, reporter, tmp_path
        )

    assert [result.status for result in reporter.results] == statuses
    if names is not None:
        query = parse_qs(urlsplit(http.request_sequence[1][0]).query)
        assert query["generation"] == ["9"]


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
@pytest.mark.parametrize(
    ("checkpoint", "status"), [("SUMMARY", "passed"), ("GCP_PREREQUISITES", "failed")]
)
def test_report_passes_only_after_the_last_check(
    tree: Path, tmp_path: Path, checkpoint: str, status: str
) -> None:
    """A crash after a passing check must not leave a report that says passed."""
    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    reporter = namespace["Reporter"]()
    reporter.record(checkpoint, "check", "PASS", "ok")
    reporter.write(tmp_path, {})
    report = json.loads((tmp_path / "preflight-report.json").read_text())
    assert report["status"] == status


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
@pytest.mark.parametrize(
    ("dataloader", "image_size", "statuses"),
    [
        (None, (50, 70), ["PASS"]),
        ({"_target_": "x.y"}, (64, 96), ["PASS", "PASS"]),
        ({"_target_": "x.y"}, (50, 70), ["PASS", "FAIL"]),
    ],
    ids=["built-in loader", "files fit", "files break size_divisor"],
)
def test_preflight_blocks_files_that_break_the_model_facts(
    tree: Path,
    tmp_path: Path,
    dataloader: dict | None,
    image_size: tuple[int, int],
    statuses: list[str],
) -> None:
    """Only a configured dataloader reads file sizes, so only it can be blocked."""
    import cv2
    import numpy as np
    from omegaconf import OmegaConf

    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    check = namespace["_variant_fit_check"]

    def fake_download(storage, uri, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".png":
            image = np.zeros((*image_size, 3), dtype=np.uint8)
            cv2.imwrite(str(path), image)
        else:
            path.write_text("0 0.5 0.5 0.4 0.4\n")
        return path

    check.__globals__["download_object"] = fake_download
    cfg = OmegaConf.create(
        {
            "model": {"details": {"size_divisor": 32}},
            "train": {"dataloader": dataloader},
        }
    )
    files = {"images/a.png": {"generation": 1}, "annotations/a.txt": {"generation": 2}}
    reporter = namespace["Reporter"]()

    blocked = pytest.raises(namespace["PreflightFailure"])
    with blocked if "FAIL" in statuses else nullcontext():
        check(None, "gs://bucket/data/d/v1", cfg, files, reporter)

    assert [result.status for result in reporter.results][-len(statuses) :] == statuses


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
@pytest.mark.parametrize(
    ("listed", "statuses"),
    [(["a.png"], ["PASS", "PASS", "PASS"]), (["a.tif"], ["PASS", "PASS", "FAIL"])],
    ids=["names match", "converted image keeps its old name"],
)
def test_preflight_matches_recipe_paths_and_label_names_to_the_dataset(
    tree: Path, listed: list[str], statuses: list[str]
) -> None:
    """A path in the recipe and a name in a COCO list must exist in the payload."""
    from omegaconf import OmegaConf

    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    check = namespace["_recipe_path_checks"]

    def fake_download(storage, uri, path):
        path.write_text(json.dumps({"images": [{"file_name": n} for n in listed]}))
        return path

    check.__globals__["download_object"] = fake_download
    loader = {
        "_target_": "x.y",
        "images": "${data.root}/images",
        "labels": "${data.root}/annotations/train.json",
    }
    cfg = OmegaConf.create({"data": {"root": "/d"}, "train": {"dataloader": loader}})
    files = {
        "images/a.png": {"generation": 1},
        "annotations/train.json": {"generation": 2},
    }
    reporter = namespace["Reporter"]()

    blocked = pytest.raises(namespace["PreflightFailure"])
    with blocked if "FAIL" in statuses else nullcontext():
        check(None, "gs://bucket/data/d/v1", cfg, files, reporter)

    assert [result.status for result in reporter.results][-len(statuses) :] == statuses


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
def test_preflight_corrects_the_dataset_and_stops_the_stale_run(
    tree: Path, tmp_path: Path
) -> None:
    """With a correction configured, preflight publishes a Variant and re-points the run."""
    import cv2
    import numpy as np
    from omegaconf import OmegaConf

    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    check = namespace["_variant_fit_check"]
    globals_ = check.__globals__
    calls: dict[str, object] = {}

    def fake_download(storage, uri, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".png":
            cv2.imwrite(str(path), np.zeros((50, 70, 3), dtype=np.uint8))
        else:
            path.write_text("0 0.5 0.5 0.4 0.4\n")
        return path

    def fake_correct(**kwargs):
        calls["variant_root"] = kwargs["variant_root"]
        calls["details"] = kwargs["details"]
        calls["seed"] = kwargs["seed"]
        return "gs://bucket/data/d-fit/v1", 42

    def fake_write(**kwargs):
        calls["settings"] = kwargs

    globals_.update(
        download_object=fake_download,
        correct_published_dataset=fake_correct,
        write_run_settings=fake_write,
    )
    cfg = OmegaConf.create(
        {
            "model": {"details": {"size_divisor": 32}, "architecture": {"id": "m"}},
            "train": {"dataloader": {"_target_": "x.y"}, "seed": 3},
            "tracking": {"tracking_uri": "x", "experiment_name": "e"},
        }
    )
    files = {"images/a.png": {"generation": 1}, "annotations/a.txt": {"generation": 2}}
    facts = {"project_id": "p", "run_id": "old-run", "run_parameter": "settings"}
    correction = namespace["VariantCorrection"](dvc_repo=tmp_path, new_run_id="new-run")
    reporter = namespace["Reporter"]()

    with pytest.raises(namespace["PreflightFailure"]):
        check(None, "gs://bucket/data/d/v1", cfg, files, reporter, facts, correction)

    assert calls["variant_root"] == tmp_path / "data" / "d-fit" / "v1"
    assert calls["seed"] == 3
    assert calls["settings"] == {
        "project": "p",
        "parameter": "settings",
        "from_run_id": "old-run",
        "new_run_id": "new-run",
        "artifact_prefix": "data/d-fit/v1",
        "manifest_generation": 42,
    }
    last = reporter.results[-1]
    assert (last.name, last.status) == ("rerun_with_corrected_dataset", "FAIL")
    assert "--var run_id=new-run" in last.detail
