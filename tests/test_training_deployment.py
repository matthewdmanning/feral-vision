"""Regression tests for the deliberately singular GPU training deployment path."""

from __future__ import annotations

from pathlib import Path
import runpy
import subprocess
import tempfile
from unittest.mock import patch

import pytest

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


def test_gpu_deployment_requires_explicit_run_config_name() -> None:
    """The generic GPU deployment accepts any Run Recipe and has no task default."""
    locals_tf = (ROOT / "terraform" / "runs" / "training_vm" / "locals.tf").read_text()
    assert "run_settings.run_config_name" not in locals_tf
    assert "detection" not in locals_tf
    container = (ROOT / "scripts" / "runs" / "container_train.sh").read_text()
    assert ': "${CONFIG_NAME:?CONFIG_NAME must name the Hydra Run Recipe}"' in container
    assert "detection" not in container


def test_only_one_gpu_training_dockerfile_exists() -> None:
    dockerfiles = sorted(ROOT.glob("deploy/**/Dockerfile.gcp"))
    assert dockerfiles == [ROOT / "deploy" / "Dockerfile.gcp"]


def test_only_one_container_training_entrypoint_exists() -> None:
    entrypoints = sorted((ROOT / "scripts" / "runs").glob("*container_train*.sh"))
    assert entrypoints == [ROOT / "scripts" / "runs" / "container_train.sh"]


def test_gpu_runtime_uses_dataset_manifest_and_not_dvc() -> None:
    runtime_paths = [
        ROOT
        / "terraform"
        / "runs"
        / "training_vm"
        / "templates"
        / "trainer_startup.sh.tftpl",
        ROOT / "scripts" / "runs" / "container_train.sh",
    ]
    runtime = "\n".join(path.read_text().lower() for path in runtime_paths)

    assert "dataset-artifact.json" in runtime
    for forbidden in ("dvc init", "dvc add", "dvc repro", "dvc.lock"):
        assert forbidden not in runtime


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


def test_vm_authenticates_registry_before_pull_and_checks_host_gpu_runtime() -> None:
    startup = (
        ROOT
        / "terraform"
        / "runs"
        / "training_vm"
        / "templates"
        / "trainer_startup.sh.tftpl"
    ).read_text()

    assert 'stage="verify_container_runtime"' in startup
    assert "command -v nvidia-smi" in startup
    authenticate = startup.index("docker login --username oauth2accesstoken")
    pull = startup.index('docker pull "$training_image"')
    assert authenticate < pull


def _startup() -> str:
    return (
        ROOT
        / "terraform"
        / "runs"
        / "training_vm"
        / "templates"
        / "trainer_startup.sh.tftpl"
    ).read_text()


def test_vm_startup_calls_no_gcloud() -> None:
    assert "gcloud" not in _startup()


def test_vm_startup_runs_python_by_full_path() -> None:
    """Host and container Python never depend on PATH."""
    import ast

    startup = _startup()
    assert "readonly host_python=/usr/bin/python3" in startup
    assert "readonly container_python=/workspace/.venv/bin/python" in startup
    assert 'test -x "$host_python"' in startup
    # The host check runs before the first host-side Google call.
    assert startup.index('test -x "$host_python"') < startup.index(
        "host_google token |"
    )
    assert "in_container python " not in startup
    assert 'in_container "$container_python" -m' in startup
    # Ubuntu 22.04 ships Python 3.10; the helper must parse there.
    helper = startup.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    ast.parse(helper, feature_version=(3, 10))


def test_vm_host_helper_uploads_with_a_metadata_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Run the startup's stdlib-only host helper with a fake network."""
    import io
    import json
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


def test_preflight_and_launcher_pin_the_handoff() -> None:
    preflight = (ROOT / "terraform" / "preflight" / "preflight.py").read_text()
    launcher = (ROOT / "scripts" / "runs" / "deploy_training_vm.sh").read_text()

    assert "deployment-manifest.json" in preflight
    assert "terraform_plan_sha256" in preflight
    assert "dataset_artifact_sha256" in preflight
    assert "terraform_plan_sha256" in launcher
    assert "dataset_artifact_sha256" in launcher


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
    calls: list[tuple[str, int | None, str | None]] = []
    answers: list[list[dict[str, str]]] = []

    def fake_list(storage, uri, *, max_results=None, match_glob=None):
        calls.append((uri, max_results, match_glob))
        return answers.pop(0)

    # run_path returns a copy; patch the globals the functions actually read.
    module_globals = namespace["_run_id_unused"].__globals__
    module_globals["create_service"] = lambda *_: object()
    module_globals["list_objects"] = fake_list
    facts = {"run_id": "run-1", "artifact_prefix": "gs://out/runs"}

    answers[:] = [[], [], []]
    namespace["_run_id_unused"](facts, namespace["Reporter"]())
    assert calls == [
        ("gs://out/runs", None, "runs/*/data/*/*/run-1/**"),
        ("gs://out/runs", None, "runs/*/datasets/*/*/*/run-1/**"),
        ("gs://out/runs", None, "runs/*/run-1/**"),
    ]

    for used in (
        [[{"name": "runs/detection/data/a/v1/run-1/x"}], [], []],
        [[], [{"name": "runs/detection/datasets/s/t/a/run-1/x"}], []],
        [[], [], [{"name": "runs/detection/run-1/x"}]],
    ):
        answers[:] = used
        with pytest.raises(namespace["PreflightFailure"]):
            namespace["_run_id_unused"](facts, namespace["Reporter"]())


@pytest.mark.parametrize("tree", [ROOT, REPOSITORY_ROOT / "src" / "templates"])
@pytest.mark.parametrize("annotation", ["instances.json", "a.txt", "lists/a.csv", None])
def test_preflight_accepts_any_annotation_format(
    tree: Path, annotation: str | None
) -> None:
    """Preflight compares the payload with the manifest, not with file names."""
    namespace = runpy.run_path(str(tree / "terraform" / "preflight" / "preflight.py"))
    check = namespace["_dataset_payload_checks"]
    names = ["images/001/a.jpg", *([f"annotations/{annotation}"] if annotation else [])]
    manifest = {"files": {name: {"generation": 5, "sha256": "0"} for name in names}}
    # The JSON API returns generations as strings and lists folder placeholders.
    listed = [{"name": "data/x/v1/payload/images/", "generation": "1"}] + [
        {"name": f"data/x/v1/payload/{name}", "generation": "5"} for name in names
    ]

    with patch.dict(check.__globals__, {"list_objects": lambda *_: listed}):
        reporter = namespace["Reporter"]()
        check(object(), "gs://bucket/data/x/v1", manifest, reporter)
        assert [result.status for result in reporter.results] == ["PASS", "PASS"]

        listed[-1]["generation"] = "6"
        with pytest.raises(namespace["PreflightFailure"], match="was replaced"):
            check(object(), "gs://bucket/data/x/v1", manifest, reporter)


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
