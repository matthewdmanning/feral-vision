"""Launcher wait loop for terminal training evidence."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import googleapiclient.discovery_cache
import pytest
from googleapiclient.http import HttpMockSequence

from scripts.runs import wait_for_training as module
from sightkit_learn.google_cloud import create_service

SHA = "a" * 64

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


def run_wait(tmp_path: Path, status: str, evidence: list[dict | None]) -> int:
    """Run the loop with a fake VM status and a sequence of evidence reads."""
    clock = iter(range(100))
    with (
        patch.object(module, "instance_status", return_value=status),
        patch.object(module, "save_serial_output"),
        patch.object(module, "read_evidence", side_effect=evidence),
    ):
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
            compute=object(),
            storage=object(),
            sleep=lambda _: None,
            clock=lambda: next(clock),
        )


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------


def test_finished_with_matching_lineage_succeeds(tmp_path: Path) -> None:
    finished = {"status": "FINISHED", "dataset_artifact_sha256": SHA}
    assert run_wait(tmp_path, "RUNNING", [None, finished]) == 0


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
    documents = Path(googleapiclient.discovery_cache.__file__).parent / "documents"
    storage = create_service(
        "storage",
        "v1",
        http=HttpMockSequence(
            [
                ({"status": "200"}, (documents / "storage.v1.json").read_text()),
                ({"status": "404"}, json.dumps({"error": {"code": 404}})),
            ]
        ),
    )

    assert (
        module.read_evidence(
            storage, "gs://example-out/run/e.json", tmp_path / "e.json"
        )
        is None
    )
