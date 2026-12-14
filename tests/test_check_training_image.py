"""Artifact Registry check that runs before any training-image build."""

from __future__ import annotations

import json
from pathlib import Path

import googleapiclient.discovery_cache
import pytest
from googleapiclient.http import HttpMockSequence

from scripts.cloud.check_training_image import check_training_image, main

IMAGE_PATH = "us-east4-docker.pkg.dev/fixture-project/feral-docker/trainer"
NEWER = "sha256:" + "a" * 64
OLDER = "sha256:" + "b" * 64

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


def registry_http(*responses: tuple[str, object]) -> HttpMockSequence:
    """Serve the Artifact Registry discovery document, then each (status, body)."""
    documents = Path(googleapiclient.discovery_cache.__file__).parent / "documents"
    discovery = (documents / "artifactregistry.v1.json").read_text()
    return HttpMockSequence(
        [({"status": "200"}, discovery)]
        + [({"status": status}, json.dumps(body)) for status, body in responses]
    )


def run_check(http: HttpMockSequence) -> int:
    return check_training_image(
        "fixture-project", "us-east4", "feral-docker", "trainer", http=http
    )


# ---------------------------------------------------------------------------
# Registry outcomes
# ---------------------------------------------------------------------------


def test_prints_newest_reference_when_found(capsys: pytest.CaptureFixture) -> None:
    http = registry_http(
        ("200", {}),
        (
            "200",
            {
                "dockerImages": [
                    {
                        "uri": f"{IMAGE_PATH}@{OLDER}",
                        "uploadTime": "2026-11-01T00:00:00Z",
                    },
                    {
                        "uri": f"{IMAGE_PATH}@{NEWER}",
                        "tags": ["candidate"],
                        "uploadTime": "2026-12-07T00:00:00Z",
                    },
                    {
                        "uri": f"{IMAGE_PATH}-other@{NEWER}",
                        "uploadTime": "2026-12-08T00:00:00Z",
                    },
                ]
            },
        ),
    )

    assert run_check(http) == 0
    out, err = capsys.readouterr()
    assert out.splitlines() == [f"{IMAGE_PATH}@{NEWER}"]
    assert "2 push(es) found" in err
    assert "FOUND" in err


def test_tag_selects_only_the_push_with_that_tag(
    capsys: pytest.CaptureFixture,
) -> None:
    images = {
        "dockerImages": [
            {"uri": f"{IMAGE_PATH}@{OLDER}", "tags": ["candidate"], "uploadTime": "1"},
            {"uri": f"{IMAGE_PATH}@{NEWER}", "tags": ["other"], "uploadTime": "2"},
        ]
    }
    http = registry_http(("200", {}), ("200", images))

    code = check_training_image(
        "fixture-project",
        "us-east4",
        "feral-docker",
        "trainer",
        tag="candidate",
        http=http,
    )

    assert code == 0
    assert capsys.readouterr().out.splitlines() == [f"{IMAGE_PATH}@{OLDER}"]


def test_reports_not_found_with_next_action(capsys: pytest.CaptureFixture) -> None:
    assert run_check(registry_http(("200", {}), ("200", {}))) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "NOT FOUND" in err
    assert "NEXT" in err


def test_separates_bad_repository_from_not_found(
    capsys: pytest.CaptureFixture,
) -> None:
    error = {"error": {"code": 404, "message": "Requested entity was not found."}}

    assert run_check(registry_http(("404", error))) == 3
    _, err = capsys.readouterr()
    assert "FAIL   REPOSITORY" in err
    assert "404" in err
    assert "Check --project, --region, and --repository." in err


def test_rejects_missing_option(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.delenv("TRAINING_IMAGE_NAME", raising=False)

    code = main(
        ["--project", "p", "--region", "us-east4", "--repository", "feral-docker"]
    )

    assert code == 2
    assert "missing --image" in capsys.readouterr().err
