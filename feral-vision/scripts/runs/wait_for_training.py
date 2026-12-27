"""Wait for terminal training evidence from the GPU training VM.

deploy_training_vm.sh runs this after Terraform apply. It checks that the VM is RUNNING,
then polls the serial console and the run's training-evidence.json until the
run finishes, fails, or times out. Authentication uses Application Default
Credentials.

Exit codes: 0 the run finished with matching dataset lineage; 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from googleapiclient.errors import HttpError

from sightkit_learn.google_cloud import create_service, download_object, execute


def checkpoint(step: str, message: str) -> None:
    """Print one launcher checkpoint in the deploy_training_vm.sh format."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[gpu-run] {stamp} {step:<22} {message}", flush=True)


def instance_status(compute: Any, project: str, zone: str, instance: str) -> str:
    """Return the Compute Engine status of the training VM."""
    response = execute(
        compute.instances().get(project=project, zone=zone, instance=instance)
    )
    return str(response.get("status", ""))


def save_serial_output(
    compute: Any, project: str, zone: str, instance: str, path: Path
) -> None:
    """Write serial port 1 to ``path``. A failed read keeps the last copy."""
    try:
        response = execute(
            compute.instances().getSerialPortOutput(
                project=project, zone=zone, instance=instance, port=1
            )
        )
    except HttpError:
        return  # The console is diagnostic only; the evidence file decides the result.
    path.write_text(response.get("contents", ""))


def read_evidence(storage: Any, uri: str, path: Path) -> dict[str, Any] | None:
    """Download the evidence file, or return None while it does not exist yet."""
    try:
        download_object(storage, uri, path)
    except HttpError as error:
        if error.status_code == 404:
            return None
        raise
    return json.loads(path.read_text(encoding="utf-8"))


def wait_for_training(
    *,
    project: str,
    zone: str,
    instance: str,
    artifact_uri: str,
    startup_log: Path,
    evidence_path: Path,
    expected_dataset_sha256: str,
    timeout_seconds: float,
    poll_seconds: float,
    compute: Any,
    storage: Any,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Poll until terminal evidence arrives and return the launcher exit code."""
    checkpoint("INSTANCE", f"checking {instance} in {zone}")
    status = instance_status(compute, project, zone, instance)
    if status != "RUNNING":
        checkpoint("INSTANCE", f"FAIL status={status}")
        return 1
    checkpoint("INSTANCE", f"PASS status={status}")

    evidence_uri = f"{artifact_uri.rstrip('/')}/training-evidence.json"
    checkpoint("TRAINING", f"waiting for terminal evidence at {artifact_uri}")
    deadline = clock() + timeout_seconds
    while True:
        save_serial_output(compute, project, zone, instance, startup_log)
        evidence = read_evidence(storage, evidence_uri, evidence_path)
        if evidence is not None:
            observed = evidence.get("dataset_artifact_sha256") or ""
            if observed and observed != expected_dataset_sha256:
                checkpoint("DATASET_LINEAGE", "FAIL manifest changed after preflight")
                print(f"expected={expected_dataset_sha256} observed={observed}")
                return 1
            if evidence.get("status") == "FINISHED":
                if not observed:
                    checkpoint(
                        "DATASET_LINEAGE",
                        "FAIL terminal evidence omitted dataset manifest hash",
                    )
                    return 1
                checkpoint(
                    "DATASET_LINEAGE", f"PASS dataset_artifact_sha256={observed}"
                )
                checkpoint("TRAINING", f"PASS terminal evidence={evidence_path}")
                return 0
            if evidence.get("status") == "FAILED":
                stage = evidence.get("failed_stage") or "unknown"
                checkpoint("TRAINING", f"FAIL failed_stage={stage}")
                print(f"Inspect {evidence_path} and {startup_log}")
                return 1
        if clock() >= deadline:
            checkpoint("TRAINING", f"FAIL timed out after {timeout_seconds:g}s")
            print(f"Inspect {startup_log}")
            return 1
        sleep(poll_seconds)


def main(argv: list[str] | None = None) -> int:
    """Parse the launcher's arguments and wait for the run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--artifact-uri", required=True)
    parser.add_argument("--startup-log", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--expected-dataset-sha256", required=True)
    parser.add_argument("--timeout-seconds", type=float, default=14400)
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args(argv)
    return wait_for_training(
        project=args.project,
        zone=args.zone,
        instance=args.instance,
        artifact_uri=args.artifact_uri,
        startup_log=args.startup_log,
        evidence_path=args.evidence,
        expected_dataset_sha256=args.expected_dataset_sha256,
        timeout_seconds=args.timeout_seconds,
        poll_seconds=args.poll_seconds,
        compute=create_service("compute", "v1"),
        storage=create_service("storage", "v1"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
