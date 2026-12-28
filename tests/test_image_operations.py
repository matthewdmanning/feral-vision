"""Behavioral tests for the GPU training-image build entrypoint."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = ROOT / "feral-vision" / "scripts" / "cloud" / "build_training_image.sh"
VALID_DIGEST = "sha256:" + "a" * 64
IMAGE_PATH = "us-east4-docker.pkg.dev/fixture-project/feral-docker/trainer"

# Run only in GitHub Actions, which sets GITHUB_ACTIONS=true on its Linux runners.
pytestmark = pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") != "true",
    reason="image script tests run only in GitHub Actions",
)


def _write_stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, digest: str) -> Path:
    """Put uv and gcloud stubs first on PATH; both append their calls to one file.

    The build must not call gcloud, so the gcloud stub always fails.
    """
    bin_dir = tmp_path / "bin"
    calls = tmp_path / "calls.txt"
    bin_dir.mkdir()
    _write_stub(
        bin_dir / "gcloud",
        """printf 'gcloud %s\\n' "$*" >> "$CALLS"
exit 64
""",
    )
    # Stands in for `uv run --frozen python check_training_image.py ...` and
    # `uv run --frozen python submit_cloud_build.py ...`.
    _write_stub(
        bin_dir / "uv",
        """printf 'uv %s\\n' "$*" >> "$CALLS"
if [[ " $* " == *"submit_cloud_build.py"* ]]; then
  exit "${MOCK_SUBMIT_STATUS:-0}"
fi
if [[ " $* " == *" --tag "* ]]; then
  printf '%s@%s\\n' "$MOCK_IMAGE_PATH" "$MOCK_DIGEST"
  exit 0
fi
exit "${MOCK_CHECK_STATUS:-0}"
""",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(calls))
    monkeypatch.setenv("MOCK_IMAGE_PATH", IMAGE_PATH)
    monkeypatch.setenv("MOCK_DIGEST", digest)
    return calls


def _run(*, check: bool = False) -> subprocess.CompletedProcess[str]:
    command = [
        str(BUILD_SCRIPT),
        "--project",
        "fixture-project",
        "--region",
        "us-east4",
        "--repository",
        "feral-docker",
        "--image",
        "trainer",
        "--tag",
        "candidate",
        "--service-account",
        "builder@fixture-project.iam.gserviceaccount.com",
    ]
    return subprocess.run(
        command, cwd=ROOT, check=check, capture_output=True, text=True, timeout=60
    )


def test_build_training_image_submits_canonical_build_and_returns_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_path = _environment(tmp_path, monkeypatch, VALID_DIGEST)

    result = _run(check=True)

    assert result.stdout.splitlines() == [f"{IMAGE_PATH}@{VALID_DIGEST}"]
    assert "RESULT IMAGE_DIGEST" in " ".join(result.stderr.split())
    calls = calls_path.read_text().splitlines()
    checks = [call for call in calls if "check_training_image.py" in call]
    assert len(checks) == 2
    assert all(
        "--project fixture-project --region us-east4 --repository feral-docker" in c
        for c in checks
    )
    assert checks[-1].endswith("--image trainer --tag candidate")
    submits = [call for call in calls if "submit_cloud_build.py" in call]
    assert len(submits) == 1
    assert "--config feral-vision/deploy/cloudbuild.training-image.yaml" in submits[0]
    assert (
        "--service-account builder@fixture-project.iam.gserviceaccount.com"
        in submits[0]
    )
    assert f"--substitution _TRAINING_IMAGE={IMAGE_PATH}:candidate" in submits[0]
    assert f"--substitution _CACHE_IMAGE={IMAGE_PATH}:buildcache" in submits[0]
    assert not any(call.startswith("gcloud") for call in calls)


def test_build_training_image_rejects_non_digest_registry_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _environment(tmp_path, monkeypatch, "not-a-digest")

    result = _run()

    assert result.returncode == 1
    assert "Artifact Registry returned an invalid digest" in result.stderr
    assert "NEXT" in result.stderr
    assert result.stdout == ""


def test_build_training_image_stops_when_repository_check_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_path = _environment(tmp_path, monkeypatch, VALID_DIGEST)
    monkeypatch.setenv("MOCK_CHECK_STATUS", "3")

    result = _run()

    assert result.returncode == 1
    assert "FAIL   ARTIFACT_REGISTRY" in result.stderr
    assert not any(
        "submit_cloud_build.py" in call for call in calls_path.read_text().splitlines()
    )


def test_build_training_image_stops_when_the_build_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_path = _environment(tmp_path, monkeypatch, VALID_DIGEST)
    monkeypatch.setenv("MOCK_SUBMIT_STATUS", "1")

    result = _run()

    assert result.returncode == 1
    assert "FAIL   CLOUD_BUILD" in result.stderr
    assert result.stdout == ""
    assert not any(
        "--tag candidate" in call for call in calls_path.read_text().splitlines()
    )
