"""Launcher wait loop for terminal training evidence."""

from __future__ import annotations

import json
from pathlib import Path

import googleapiclient.discovery_cache
import pytest
from googleapiclient.http import HttpMockSequence

from scripts.runs import wait_for_training as module
from sightkit_learn.google_cloud import create_service

SHA = "a" * 64

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


def _service(api: str, version: str, *replies: tuple[dict[str, str], str]):
    """Build Google's client on its official HTTP mock, which replies in order."""
    documents = Path(googleapiclient.discovery_cache.__file__).parent / "documents"
    discovery = (documents / f"{api}.{version}.json").read_text()
    return create_service(
        api, version, http=HttpMockSequence([({"status": "200"}, discovery), *replies])
    )


def run_wait(tmp_path: Path, status: str, evidence: list[dict | None]) -> int:
    """Run the loop on scripted API replies; ``None`` is evidence not written yet."""
    clock = iter(range(100))
    return module.wait_for_training(
        project="p",
        zone="z",
        instance="vm",
        artifact_uri="gs://example-out/run",
        startup_log=tmp_path / "startup.log",
        evidence_path=tmp_path / "training-evidence.json",
        expected_dataset_sha256=SHA,
        timeout_seconds=2,
        poll_seconds=0,
        compute=_service(
            "compute",
            "v1",
            ({"status": "200"}, json.dumps({"status": status})),
            *[({"status": "200"}, json.dumps({"contents": "boot log"}))]
            * len(evidence),
        ),
        storage=_service(
            "storage",
            "v1",
            *(
                ({"status": "404"}, json.dumps({"error": {"code": 404}}))
                if item is None
                else ({"status": "200"}, json.dumps(item))
                for item in evidence
            ),
        ),
        sleep=lambda _: None,
        clock=lambda: next(clock),
    )


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------


def test_finished_with_matching_lineage_succeeds(tmp_path: Path) -> None:
    finished = {"status": "FINISHED", "dataset_artifact_sha256": SHA}
    assert run_wait(tmp_path, "RUNNING", [None, finished]) == 0
    assert (tmp_path / "startup.log").read_text() == "boot log"


@pytest.mark.parametrize(
    "evidence",
    [
        {"status": "FAILED", "failed_stage": "train"},
        {"status": "RUNNING", "dataset_artifact_sha256": "b" * 64},
        {"status": "FINISHED"},
    ],
    ids=["failed", "lineage-changed", "hash-missing"],
)
def test_terminal_problems_fail(tmp_path: Path, evidence: dict) -> None:
    assert run_wait(tmp_path, "RUNNING", [evidence]) == 1


def test_stopped_vm_fails_before_polling(tmp_path: Path) -> None:
    assert run_wait(tmp_path, "TERMINATED", []) == 1


def test_missing_evidence_times_out(tmp_path: Path) -> None:
    assert run_wait(tmp_path, "RUNNING", [None] * 10) == 1


def test_read_evidence_returns_none_while_file_is_missing(tmp_path: Path) -> None:
    missing = ({"status": "404"}, json.dumps({"error": {"code": 404}}))
    storage = _service("storage", "v1", missing)

    assert (
        module.read_evidence(
            storage, "gs://example-out/run/e.json", tmp_path / "e.json"
        )
        is None
    )
