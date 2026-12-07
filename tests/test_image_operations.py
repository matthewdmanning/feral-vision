"""Behavioral tests for the GPU training-image check and build entrypoints."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = ROOT / "feral-vision" / "scripts" / "cloud" / "build_training_image.sh"
CHECK_SCRIPT = ROOT / "feral-vision" / "scripts" / "cloud" / "check_training_image.sh"
VALID_DIGEST = "sha256:" + "a" * 64
IMAGE_PATH = "us-east4-docker.pkg.dev/fixture-project/feral-docker/trainer"

# Run only in GitHub Actions, which sets GITHUB_ACTIONS=true on its Linux runners.
pytestmark = pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") != "true",
    reason="image script tests run only in GitHub Actions",
)


def _write_mock_gcloud(path: Path) -> None:
    """Create a deterministic gcloud stub for the image-build control flow."""
    path.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$GCLOUD_CALLS"

if [[ "$1" == "auth" && "$2" == "list" ]]; then
  printf '%s' "${MOCK_ACCOUNTS-builder@example.com}"
  exit 0
fi

if [[ "$1" == "artifacts" && "$2" == "repositories" && "$3" == "describe" ]]; then
  if [[ -n "${MOCK_REPOSITORY_ERROR:-}" ]]; then
    printf '%s\n' "$MOCK_REPOSITORY_ERROR" >&2
    exit 1
  fi
  printf '%s\n' '{}'
  exit 0
fi

if [[ "$1" == "artifacts" && "$2" == "docker" && "$3" == "images" && "$4" == "list" ]]; then
  printf '%s' "${MOCK_ROWS:-}"
  exit 0
fi

if [[ "$1" == "builds" && "$2" == "submit" ]]; then
  exit 0
fi

if [[ "$1" == "artifacts" && "$2" == "docker" && "$3" == "images" && "$4" == "describe" ]]; then
  printf '%s\n' "$MOCK_DIGEST"
  exit 0
fi

printf 'unexpected gcloud call: %s\n' "$*" >&2
exit 64
"""
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, digest: str) -> Path:
    bin_dir = tmp_path / "bin"
    calls = tmp_path / "gcloud-calls.txt"
    bin_dir.mkdir()
    _write_mock_gcloud(bin_dir / "gcloud")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("GCLOUD_CALLS", str(calls))
    monkeypatch.setenv("MOCK_DIGEST", digest)
    return calls


def _command() -> list[str]:
    return [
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


def test_build_training_image_submits_canonical_build_and_returns_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_path = _environment(tmp_path, monkeypatch, VALID_DIGEST)

    result = subprocess.run(
        _command(),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == [f"{IMAGE_PATH}@{VALID_DIGEST}"]
    assert "RESULT IMAGE_DIGEST" in " ".join(result.stderr.split())

    calls = calls_path.read_text().splitlines()
    assert any(
        call.startswith("artifacts repositories describe feral-docker ")
        and "--location=us-east4" in call
        and "--project=fixture-project" in call
        for call in calls
    )
    assert any(
        call.startswith("builds submit . ")
        and "--config=feral-vision/deploy/cloudbuild.training-image.yaml" in call
        and (
            "--service-account=projects/fixture-project/serviceAccounts/"
            "builder@fixture-project.iam.gserviceaccount.com"
        )
        in call
        and (
            "--substitutions=_TRAINING_IMAGE="
            "us-east4-docker.pkg.dev/fixture-project/feral-docker/trainer:candidate"
        )
        in call
        for call in calls
    )
    assert any(
        call.startswith(
            "artifacts docker images describe "
            "us-east4-docker.pkg.dev/fixture-project/feral-docker/trainer:candidate "
        )
        for call in calls
    )


def test_build_training_image_rejects_non_digest_registry_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _environment(tmp_path, monkeypatch, "not-a-digest")

    result = subprocess.run(
        _command(),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "Artifact Registry returned an invalid digest" in result.stderr
    assert "NEXT" in result.stderr
    assert result.stdout == ""


def test_build_training_image_requires_one_active_account(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_path = _environment(tmp_path, monkeypatch, VALID_DIGEST)
    monkeypatch.setenv("MOCK_ACCOUNTS", "")

    result = subprocess.run(
        _command(), cwd=ROOT, check=False, capture_output=True, text=True
    )

    assert result.returncode == 1
    assert "FAIL   TOOLING" in result.stderr
    assert "0 active accounts, expected 1" in result.stderr
    assert not any(
        call.startswith("builds submit") for call in calls_path.read_text().splitlines()
    )


def _check_command(*extra: str) -> list[str]:
    return [
        str(CHECK_SCRIPT),
        "--project",
        "fixture-project",
        "--region",
        "us-east4",
        "--repository",
        "feral-docker",
        *extra,
    ]


def test_check_training_image_prints_newest_reference_when_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _environment(tmp_path, monkeypatch, VALID_DIGEST)
    older = "sha256:" + "b" * 64
    monkeypatch.setenv(
        "MOCK_ROWS",
        f"{IMAGE_PATH} | {VALID_DIGEST} | candidate | 2026-12-07\n"
        f"{IMAGE_PATH} | {older} |  | 2026-11-01\n",
    )

    result = subprocess.run(
        _check_command("--image", "trainer"),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == [f"{IMAGE_PATH}@{VALID_DIGEST}"]
    assert "2 push(es) found" in result.stderr
    assert "FOUND" in result.stderr


def test_check_training_image_reports_not_found_with_next_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _environment(tmp_path, monkeypatch, VALID_DIGEST)

    result = subprocess.run(
        _check_command("--image", "trainer"),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "NOT FOUND" in result.stderr
    assert "NEXT" in result.stderr


def test_check_training_image_separates_bad_repository_from_not_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _environment(tmp_path, monkeypatch, VALID_DIGEST)
    monkeypatch.setenv(
        "MOCK_REPOSITORY_ERROR", "ERROR: NOT_FOUND: Requested entity was not found."
    )

    result = subprocess.run(
        _check_command("--image", "trainer"),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 3
    assert "FAIL   REPOSITORY" in result.stderr
    assert "Requested entity was not found." in result.stderr
    assert "gcloud artifacts repositories list" in result.stderr


def test_check_training_image_rejects_missing_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _environment(tmp_path, monkeypatch, VALID_DIGEST)
    monkeypatch.delenv("TRAINING_IMAGE_NAME", raising=False)

    result = subprocess.run(
        _check_command(), cwd=ROOT, check=False, capture_output=True, text=True
    )

    assert result.returncode == 2
    assert "missing --image" in result.stderr
