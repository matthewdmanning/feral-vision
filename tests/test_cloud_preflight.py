"""Google Compute client integration used by cloud preflight."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import googleapiclient.discovery_cache
import pytest
from googleapiclient.http import HttpMockSequence

from scripts.cloud_preflight import (
    PreflightRequest,
    _recipe_check,
    _storage_checks,
    get_compute_instance,
)
from sightkit_learn.google_cloud import create_service

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


class _RecordingHttpMockSequence(HttpMockSequence):
    """Google's HTTP response sequence with a record of outgoing requests."""

    def __init__(self, responses: list[tuple[dict[str, str], str]]) -> None:
        super().__init__(responses)
        self.requests: list[tuple[str, str]] = []

    def request(
        self,
        uri: str,
        method: str = "GET",
        body: str | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: object,
    ) -> tuple[object, bytes]:
        """Record each request before returning Google's configured mock response."""
        self.requests.append((uri, method))
        return super().request(uri, method=method, body=body, headers=headers, **kwargs)


def _compute_discovery_document() -> str:
    """Read the Compute v1 discovery document packaged with Google's client."""
    path = (
        Path(googleapiclient.discovery_cache.__file__).parent
        / "documents"
        / "compute.v1.json"
    )
    return path.read_text()


# ---------------------------------------------------------------------------
# Compute Engine request shape
# ---------------------------------------------------------------------------


def test_get_compute_instance_calls_selected_compute_endpoint() -> None:
    """The client requests and returns the manifest-selected GCE instance."""
    response = {
        "kind": "compute#instance",
        "name": "feral-vision-trainer",
        "zone": "https://www.googleapis.com/compute/v1/projects/project/zones/us-central1-a",
        "status": "RUNNING",
        "serviceAccounts": [{"email": "trainer@project.iam.gserviceaccount.com"}],
    }
    http = _RecordingHttpMockSequence(
        [
            ({"status": "200"}, _compute_discovery_document()),
            ({"status": "200"}, json.dumps(response)),
        ]
    )

    instance = get_compute_instance(
        "project", "us-central1-a", "feral-vision-trainer", http=http
    )

    assert instance == response
    assert http.requests[-1] == (
        "https://compute.googleapis.com/compute/v1/projects/project/"
        "zones/us-central1-a/instances/feral-vision-trainer?alt=json",
        "GET",
    )


# ---------------------------------------------------------------------------
# Cloud Storage checks
# ---------------------------------------------------------------------------


def _request() -> PreflightRequest:
    return PreflightRequest(
        image="r/i@sha256:" + "a" * 64,
        data_reference="gs://example-data/datasets/x/dataset-artifact.json#7",
        run_recipe="detection",
        runtime_overrides=(),
        mlflow_tracking_uri="http://mlflow",
        mlflow_artifact_prefix="gs://example-out/runs",
        gcp_project="project",
        gce_zone="us-central1-a",
        gce_instance="trainer",
        data_root="/data",
        expected_python="3.12",
        expected_cuda="13.0",
    )


def _storage(*responses: tuple[dict[str, str], str]) -> object:
    path = (
        Path(googleapiclient.discovery_cache.__file__).parent
        / "documents"
        / "storage.v1.json"
    )
    http = _RecordingHttpMockSequence(
        [({"status": "200"}, path.read_text()), *responses]
    )
    return create_service("storage", "v1", http=http)


def test_storage_checks_read_write_and_clean_up_the_prefix() -> None:
    storage = _storage(
        ({"status": "200"}, json.dumps({"generation": "7"})),
        ({"status": "200"}, json.dumps({"items": []})),
        ({"status": "200"}, json.dumps({"name": "runs/_preflight/p.probe"})),
        ({"status": "204"}, ""),
    )

    checks = _storage_checks(_request(), storage)

    assert [(c.name, c.passed) for c in checks] == [
        ("data_artifact_readable", True),
        ("mlflow_artifact_prefix_readable", True),
        ("mlflow_artifact_prefix_writable", True),
        ("mlflow_artifact_probe_cleaned_up", True),
    ]
    assert checks[0].detail == "generation=7"


def test_storage_checks_record_an_api_error_and_continue() -> None:
    denied = json.dumps({"error": {"code": 403, "message": "denied"}})
    storage = _storage(
        ({"status": "403"}, denied),
        ({"status": "200"}, json.dumps({"items": [{"name": "runs/a"}]})),
        ({"status": "200"}, json.dumps({"name": "runs/_preflight/p.probe"})),
        ({"status": "204"}, ""),
    )

    checks = _storage_checks(_request(), storage)

    assert not checks[0].passed
    assert "403" in checks[0].detail
    assert all(c.passed for c in checks[1:])


# ---------------------------------------------------------------------------
# Recipe checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "passed", "detail"),
    [
        (("data.root=/data",), True, "in_channels=3"),
        (("data.root=/data", "model.details=null"), False, "in_channels is not set"),
        (("data.root=/data", "train.nope=1"), False, "train.nope"),
        (("data.root=/data", "data.image_size=641"), False, "size_divisor"),
        ((), False, "expected '/data'"),
    ],
)
def test_recipe_check_reports_configuration_problems(
    overrides: tuple[str, ...], passed: bool, detail: str
) -> None:
    check = _recipe_check(replace(_request(), runtime_overrides=overrides))

    assert check.passed is passed
    assert detail in check.detail
