#!/usr/bin/env python3
"""Fail-fast preflight for the canonical single-VM GPU training deployment.

This command never applies Terraform. It validates the repository layout,
Terraform configuration and saved plan, required GCP resources, and the exact
published Dataset Artifact manifest. With ``--variant-dvc-repo`` it may also
change its output: when a recipe's own dataloader reads image files that break
``model.details``, it makes a corrected Dataset Variant, registers it with DVC,
publishes it, and creates a new run-settings version. The saved plan is then
stale, so the run fails until it is repeated with the new ``run_id``. A passing run writes a hash-pinned
deployment-manifest.json consumed by scripts/runs/deploy_training_vm.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

import google.auth
from dotenv import dotenv_values
from google.auth.exceptions import GoogleAuthError
from googleapiclient.errors import HttpError
from hydra import compose, initialize_config_dir

from sightkit_learn.config.dataset_paths import (
    check_label_file_names,
    check_recipe_paths,
    list_label_files,
)
from sightkit_learn.config.requirements import (
    Finding,
    check_annotation_type,
    check_box_files,
    check_dataset_classes,
    check_image_files,
    check_recipe_model,
    required_image_channels,
    sample_box_files,
    used_annotation_types,
)
from sightkit_learn.config.store import register_configs
from sightkit_learn.data.annotations import ANNOTATION_TYPES, group_annotation_files
from sightkit_learn.data.image_measurements import read_image_measurements
from sightkit_learn.data.stage_dataset_artifact import check_payload, manifest_files
from sightkit_learn.data.variant_correction import find_mismatches
from sightkit_learn.data.variant_workflow import (
    correct_published_dataset,
    loader_reads_file_sizes,
    log_variant_to_mlflow,
    register_with_script,
    write_run_settings,
)
from sightkit_learn.storage_layout import (
    dataset_artifact_prefix,
    parse_dataset_artifact_prefix,
)
from sightkit_learn.google_cloud import (
    CLOUD_PLATFORM,
    create_service,
    delete_object,
    docker_image_name,
    download_object,
    execute,
    list_objects,
    split_gcs_uri,
    upload_file,
)

CLOUD_PLATFORM_SCOPES = {
    "cloud-platform",
    "https://www.googleapis.com/auth/cloud-platform",
}
TRAINING_IMAGE_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._/@:-]*@sha256:[0-9a-f]{64}$")
BOOT_IMAGE_PATTERN = re.compile(r"(?:^|/)projects/([^/]+)/global/images/([^/]+)$")
CANONICAL_BOOT_FAMILY = "pytorch-2-9-cu129-ubuntu-2204-nvidia-580"


@dataclass
class CheckResult:
    """Result record for a single preflight checkpoint."""

    checkpoint: str
    name: str
    status: str
    detail: str
    duration_seconds: float = 0.0
    command: list[str] | None = None


@dataclass(frozen=True)
class VariantCorrection:
    """Settings that let preflight correct a Dataset and re-point the run.

    Parameters
    ----------
    dvc_repo : Path
        DVC repository that registers the Variant.
    new_run_id : str
        ``run_id`` of the run-settings version that names the new Artifact.
    seed : int
        Seed of the correction, recorded with the Variant.
    """

    dvc_repo: Path
    new_run_id: str
    seed: int


class PreflightFailure(RuntimeError):
    """A blocking deployment-preflight failure."""


class Reporter:
    """Record ordered checkpoints to stdout and durable reports."""

    def __init__(self) -> None:
        self.started_at = datetime.now(UTC)
        self.results: list[CheckResult] = []
        self.secrets: tuple[str, ...] = ()

    @staticmethod
    def _redact_command(command: Iterable[str]) -> list[str]:
        parts = list(command)
        redacted: list[str] = []
        redact_next_var = False
        for part in parts:
            if redact_next_var:
                redacted.append(f"{part.split('=', 1)[0]}=<redacted>")
                redact_next_var = False
                continue
            redacted.append(part)
            redact_next_var = part == "-var"
        return redacted

    def record(
        self,
        checkpoint: str,
        name: str,
        status: str,
        detail: str,
        *,
        duration: float = 0.0,
        command: Iterable[str] | None = None,
    ) -> None:
        """Record one checkpoint result with redaction applied."""
        for secret in self.secrets:
            detail = detail.replace(secret, "<redacted>")
            if command:
                command = [part.replace(secret, "<redacted>") for part in command]
        result = CheckResult(
            checkpoint=checkpoint,
            name=name,
            status=status,
            detail=detail,
            duration_seconds=round(duration, 3),
            command=self._redact_command(command) if command else None,
        )
        self.results.append(result)
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"[{stamp}] [{checkpoint}] {status:5} {name}: {detail}", flush=True)

    def assertion(
        self, checkpoint: str, name: str, condition: bool, detail: str
    ) -> None:
        """Record a pass/fail assertion and raise on failure."""
        self.record(checkpoint, name, "PASS" if condition else "FAIL", detail)
        if not condition:
            raise PreflightFailure(f"{checkpoint}/{name} failed: {detail}")

    def warning(self, checkpoint: str, name: str, detail: str) -> None:
        """Record a non-blocking warning checkpoint."""
        self.record(checkpoint, name, "WARN", detail)

    def command(
        self,
        checkpoint: str,
        name: str,
        command: list[str],
        *,
        cwd: Path | None = None,
        required: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a subprocess command and record its outcome."""
        start = time.monotonic()
        completed = subprocess.run(
            [shutil.which(command[0]) or command[0], *command[1:]],
            cwd=cwd,
            text=True,
            capture_output=True,
            input=input_text,
            check=False,
        )
        duration = time.monotonic() - start
        output = "\n".join(filter(None, (completed.stdout, completed.stderr))).strip()
        detail = output[-1200:] if output else f"exit={completed.returncode}"
        if completed.returncode == 0:
            self.record(
                checkpoint,
                name,
                "PASS",
                detail or "ok",
                duration=duration,
                command=command,
            )
            return completed

        status = "FAIL" if required else "WARN"
        self.record(
            checkpoint,
            name,
            status,
            detail,
            duration=duration,
            command=command,
        )
        if required:
            raise PreflightFailure(f"{checkpoint}/{name} failed")
        return completed

    def api(
        self,
        checkpoint: str,
        name: str,
        call: Callable[[], Any],
        detail: Callable[[Any], str] = lambda _: "ok",
    ) -> Any:
        """Run one Google Cloud API call; record PASS, or FAIL and stop."""
        start = time.monotonic()
        try:
            result = call()
        except (GoogleAuthError, HttpError, OSError, ValueError) as exc:
            self.record(
                checkpoint,
                name,
                "FAIL",
                str(exc)[-1200:],
                duration=time.monotonic() - start,
            )
            raise PreflightFailure(f"{checkpoint}/{name} failed") from exc
        self.record(
            checkpoint, name, "PASS", detail(result), duration=time.monotonic() - start
        )
        return result

    def write(self, report_dir: Path, metadata: dict[str, Any]) -> None:
        """Write JSON and text preflight reports to ``report_dir``."""
        report_dir.mkdir(parents=True, exist_ok=True)
        # Only the last checkpoint proves that every check ran.
        passed = bool(self.results) and (
            self.results[-1].checkpoint == "SUMMARY"
            and self.results[-1].status == "PASS"
        )
        payload = {
            "schema_version": 1,
            "status": "passed" if passed else "failed",
            "started_at": self.started_at.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "metadata": metadata,
            "results": [asdict(result) for result in self.results],
        }
        report_json = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        for secret in self.secrets:
            report_json = report_json.replace(secret, "<redacted>")
        (report_dir / "preflight-report.json").write_text(report_json)
        lines = [
            f"Terraform GPU deployment preflight: {payload['status'].upper()}",
            f"Started:  {payload['started_at']}",
            f"Finished: {payload['finished_at']}",
            "",
        ]
        lines.extend(
            f"[{result.checkpoint}] {result.status:5} {result.name}: {result.detail}"
            for result in self.results
        )
        (report_dir / "preflight-report.txt").write_text("\n".join(lines) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repository_checks(repository_root: Path, reporter: Reporter) -> None:
    checkpoint = "REPOSITORY_CHECKS"

    run_recipes = sorted((repository_root / "conf" / "runs").glob("*.yaml"))
    reporter.assertion(
        checkpoint,
        "run_recipes_present",
        bool(run_recipes),
        f"run recipes={[path.name for path in run_recipes]}",
    )

    training_dockerfiles = sorted(repository_root.glob("deploy/**/Dockerfile.gcp"))
    canonical_dockerfile = repository_root / "deploy" / "Dockerfile.gcp"
    reporter.assertion(
        checkpoint,
        "single_training_dockerfile",
        training_dockerfiles == [canonical_dockerfile],
        "training Dockerfiles="
        f"{[str(path.relative_to(repository_root)) for path in training_dockerfiles]}",
    )

    entrypoints = sorted(
        (repository_root / "scripts" / "runs").glob("*container_train*.sh")
    )
    canonical_entrypoint = repository_root / "scripts" / "runs" / "container_train.sh"
    reporter.assertion(
        checkpoint,
        "single_container_entrypoint",
        entrypoints == [canonical_entrypoint],
        "container entrypoints="
        f"{[str(path.relative_to(repository_root)) for path in entrypoints]}",
    )

    startup_template = (
        repository_root
        / "terraform"
        / "runs"
        / "training_vm"
        / "templates"
        / "trainer_startup.sh.tftpl"
    )
    reporter.assertion(
        checkpoint,
        "startup_template_exists",
        startup_template.is_file(),
        str(startup_template),
    )

    runtime = (
        f"{startup_template.read_text()}\n{canonical_entrypoint.read_text()}".lower()
    )
    forbidden = [
        token
        for token in ("dvc init", "dvc add", "dvc repro", "dvc.lock")
        if token in runtime
    ]
    reporter.assertion(
        checkpoint,
        "no_gpu_runtime_dvc",
        not forbidden,
        f"forbidden runtime tokens={forbidden}"
        if forbidden
        else "no DVC runtime commands or lockfile gates",
    )
    reporter.assertion(
        checkpoint,
        "dataset_manifest_is_runtime_input",
        "dataset-artifact.json" in runtime,
        "dataset-artifact.json must be staged and verified before training",
    )


def _record_finding(checkpoint: str, finding: Finding, reporter: Reporter) -> None:
    """Record one comparison of a recipe, its Dataset, and its model."""
    if finding.status == "WARN":
        reporter.warning(checkpoint, finding.name, finding.detail)
    else:
        reporter.assertion(
            checkpoint, finding.name, finding.status == "PASS", finding.detail
        )


def _recipe_checks(repository_root: Path, recipe: str, reporter: Reporter) -> Any:
    """Block a recipe whose images, task, or classes do not fit its model.

    Parameters
    ----------
    repository_root : Path
        Production folder that holds ``conf/``.
    recipe : str
        Run Recipe name: its file name in ``conf/runs/`` without ``.yaml``.
    reporter : Reporter
        Blocking preflight checkpoint recorder.

    Returns
    -------
    Any
        The composed recipe.
    """
    register_configs()
    with initialize_config_dir(
        version_base=None, config_dir=str(repository_root / "conf")
    ):
        cfg = compose(config_name=f"runs/{recipe}")
    try:
        channels = required_image_channels(cfg)
    except ValueError as exc:
        passed, detail = False, str(exc)
    else:
        passed, detail = True, f"every training image must have {channels} channel(s)"
    reporter.assertion("RECIPE_CHECKS", "image_channels_declared", passed, detail)
    for finding in check_recipe_model(cfg):
        _record_finding("RECIPE_CHECKS", finding, reporter)
    return cfg


def _root_resources(module: dict[str, Any]) -> list[dict[str, Any]]:
    resources = list(module.get("resources", []))
    for child in module.get("child_modules", []):
        resources.extend(_root_resources(child))
    return resources


def _output(plan: dict[str, Any], name: str) -> Any:
    value = plan.get("planned_values", {}).get("outputs", {}).get(name, {}).get("value")
    if value is None:
        raise PreflightFailure(
            f"Terraform plan did not produce required output {name!r}"
        )
    return value


def _startup_checks(script: str, inputs: dict[str, Any], reporter: Reporter) -> None:
    """Use this function to reject startup syntax and path errors before VM creation.

    Parameters
    ----------
    script : str
        Rendered startup script from the saved Terraform plan.
    inputs : dict[str, Any]
        Resolved input values from that plan.
    reporter : Reporter
        Blocking preflight checkpoint recorder.
    """
    syntax = subprocess.run(
        ["bash", "-n"], input=script.encode("utf-8"), capture_output=True, check=False
    )
    reporter.assertion(
        "PLAN_CHECKS",
        "startup_bash_syntax",
        syntax.returncode == 0,
        syntax.stderr.decode("utf-8", errors="replace").strip()
        or "rendered startup parses with bash -n",
    )
    paths = {}
    for name in (
        "local_ssd_mount_dir",
        "dataset_host_mount_dir",
        "dataset_container_mount_dir",
    ):
        value = str(inputs[name])
        path = PurePosixPath(value)
        reporter.assertion(
            "PLAN_CHECKS",
            f"safe_{name}",
            path.is_absolute()
            and ".." not in path.parts
            and re.fullmatch(r"/[A-Za-z0-9_./-]+", value) is not None,
            f"{name} must be an absolute shell-safe path without parent traversal",
        )
        reporter.assertion(
            "PLAN_CHECKS",
            f"rendered_{name}",
            f'readonly {name}="{value}"' in script,
            f"rendered {name} must match the reviewed input",
        )
        paths[name] = path
    local = paths["local_ssd_mount_dir"]
    host = paths["dataset_host_mount_dir"]
    container = paths["dataset_container_mount_dir"]
    reporter.assertion(
        "PLAN_CHECKS",
        "dataset_mount_mapping",
        local.is_relative_to("/mnt")
        and local != PurePosixPath("/mnt")
        and host.is_relative_to(local)
        and host != local
        and container == PurePosixPath("/data") / host.relative_to(local),
        "dataset host path must be inside the SSD and map to the same /data path",
    )
    tracking = str(inputs["mlflow_tracking_uri"])
    reporter.assertion(
        "PLAN_CHECKS",
        "shell_safe_tracking_uri",
        not any(character in tracking for character in '$`"\\\n\r'),
        "tracking URI must percent-encode shell metacharacters",
    )


def _plan_checks(plan: dict[str, Any], reporter: Reporter) -> dict[str, Any]:
    checkpoint = "PLAN_CHECKS"
    root = plan.get("planned_values", {}).get("root_module", {})
    resources = _root_resources(root)
    managed = [resource for resource in resources if resource.get("mode") == "managed"]

    reporter.assertion(
        checkpoint,
        "single_managed_resource",
        len(managed) == 1 and managed[0].get("type") == "google_compute_instance",
        f"managed resources={[(r.get('address'), r.get('type')) for r in managed]}",
    )
    trainer = managed[0]
    values = trainer.get("values", {})
    reporter.assertion(
        checkpoint,
        "trainer_address",
        trainer.get("address") == "google_compute_instance.trainer",
        f"address={trainer.get('address')}",
    )

    unsafe: list[tuple[str | None, list[str]]] = []
    for change in plan.get("resource_changes", []):
        if change.get("mode") != "managed":
            continue
        actions = change.get("change", {}).get("actions", [])
        if actions not in (["create"], ["no-op"]):
            unsafe.append((change.get("address"), actions))
    reporter.assertion(
        checkpoint,
        "no_update_replace_or_destroy",
        not unsafe,
        f"unsafe changes={unsafe}" if unsafe else "only create/no-op actions",
    )

    name = values.get("name", "")
    reporter.assertion(
        checkpoint,
        "valid_vm_name_length",
        isinstance(name, str) and 1 <= len(name) <= 63,
        f"name={name!r}, length={len(name) if isinstance(name, str) else 'unknown'}",
    )
    reporter.assertion(
        checkpoint,
        "fixed_machine_type",
        values.get("machine_type") == "n1-standard-4",
        f"machine_type={values.get('machine_type')!r}",
    )

    accelerators = values.get("guest_accelerator", [])
    reporter.assertion(
        checkpoint,
        "single_t4_gpu",
        (
            len(accelerators) == 1
            and accelerators[0].get("type") == "nvidia-tesla-t4"
            and accelerators[0].get("count") == 1
        ),
        f"guest_accelerator={accelerators}",
    )

    scratch = values.get("scratch_disk", [])
    reporter.assertion(
        checkpoint,
        "single_nvme_local_ssd",
        len(scratch) == 1 and scratch[0].get("interface") == "NVME",
        f"scratch_disk={scratch}",
    )

    scheduling = values.get("scheduling", [{}])[0]
    reporter.assertion(
        checkpoint,
        "on_demand_lifecycle",
        (
            scheduling.get("provisioning_model") == "STANDARD"
            and scheduling.get("on_host_maintenance") == "TERMINATE"
            and scheduling.get("automatic_restart") is False
            and scheduling.get("instance_termination_action") == "DELETE"
        ),
        f"scheduling={scheduling}",
    )

    interfaces = values.get("network_interface", [])
    reporter.assertion(
        checkpoint,
        "external_ipv4_configured",
        len(interfaces) == 1 and len(interfaces[0].get("access_config", [])) == 1,
        f"network_interface_count={len(interfaces)}",
    )

    service_accounts = values.get("service_account", [])
    scopes = service_accounts[0].get("scopes", []) if len(service_accounts) == 1 else []
    reporter.assertion(
        checkpoint,
        "service_account_scope",
        len(service_accounts) == 1 and bool(CLOUD_PLATFORM_SCOPES.intersection(scopes)),
        f"service_account={service_accounts}",
    )

    metadata = values.get("metadata", {})
    reporter.assertion(
        checkpoint,
        "no_first_boot_driver_install",
        "install-nvidia-driver" not in metadata,
        f"metadata_keys={sorted(metadata) if isinstance(metadata, dict) else metadata}",
    )

    forbidden_types = {
        "google_compute_subnetwork",
        "google_compute_router",
        "google_compute_router_nat",
        "google_compute_firewall",
        "google_project_iam_binding",
        "google_project_iam_member",
        "google_storage_bucket_iam_binding",
        "google_storage_bucket_iam_member",
    }
    forbidden_resources = [
        resource.get("address")
        for resource in managed
        if resource.get("type") in forbidden_types
    ]
    reporter.assertion(
        checkpoint,
        "no_shared_network_or_iam_ownership",
        not forbidden_resources,
        f"forbidden managed resources={forbidden_resources}"
        if forbidden_resources
        else "none",
    )

    run_config_name = str(_output(plan, "run_config_name"))
    startup_script = values.get("metadata_startup_script", "")
    reporter.assertion(
        checkpoint,
        "canonical_startup_script",
        (
            isinstance(startup_script, str)
            and f'readonly run_config_name="{run_config_name}"' in startup_script
            and "dataset-artifact.json" in startup_script
            and "dvc init" not in startup_script.lower()
            and "dvc repro" not in startup_script.lower()
            and "dvc.lock" not in startup_script.lower()
        ),
        "rendered startup must use the configured run_config_name + dataset-artifact.json and contain no GPU-side DVC",
    )

    _startup_checks(
        startup_script,
        {name: record["value"] for name, record in plan["variables"].items()},
        reporter,
    )

    training_image = str(_output(plan, "training_image"))
    reporter.assertion(
        checkpoint,
        "digest_pinned_training_image",
        bool(TRAINING_IMAGE_PATTERN.fullmatch(training_image)),
        training_image,
    )

    boot_image = str(_output(plan, "boot_image"))
    boot_match = BOOT_IMAGE_PATTERN.search(boot_image)
    reporter.assertion(
        checkpoint,
        "concrete_boot_image",
        boot_match is not None
        and "/global/images/family/" not in boot_image
        and CANONICAL_BOOT_FAMILY in boot_image,
        boot_image,
    )

    return {
        "run_id": _output(plan, "run_id"),
        "run_parameter": plan.get("variables", {})
        .get("run_parameter", {})
        .get("value"),
        "project_id": _output(plan, "project_id"),
        "zone": _output(plan, "trainer_zone"),
        "network_name": _output(plan, "network_name"),
        "service_account": _output(plan, "trainer_service_account"),
        "machine_type": _output(plan, "trainer_machine_type"),
        "gpu_type": _output(plan, "trainer_gpu_type"),
        "boot_image": boot_image,
        "training_image": training_image,
        "dataset_uri": _output(plan, "dataset_artifact_uri"),
        "dataset_manifest_generation": str(
            _output(plan, "dataset_manifest_generation")
        ),
        "run_artifact_uri": _output(plan, "run_artifact_uri"),
        "run_config_name": run_config_name,
        "artifact_prefix": plan.get("variables", {})
        .get("artifact_prefix", {})
        .get("value"),
        "vm_name": _output(plan, "trainer_instance_name"),
    }


def _quota_available(quotas: list[dict[str, Any]], metric: str) -> float | None:
    quota = next((item for item in quotas if item.get("metric") == metric), None)
    if not quota:
        return None
    return float(quota.get("limit", 0)) - float(quota.get("usage", 0))


def _standard_quota(
    quotas: list[dict[str, Any]],
    metric: str,
) -> tuple[str, float] | None:
    available = _quota_available(quotas, metric)
    if available is None:
        return None
    return metric, available


def _dataset_payload_checks(
    storage: Any, dataset_uri: str, manifest: Any, reporter: Reporter
) -> None:
    """Block a deployment whose stored payload differs from its manifest.

    Parameters
    ----------
    storage : Any
        Cloud Storage JSON API client.
    dataset_uri : str
        Dataset Artifact URI, without a trailing slash.
    manifest : Any
        Parsed ``dataset-artifact.json``.
    reporter : Reporter
        Blocking preflight checkpoint recorder.
    """
    checkpoint = "GCP_PREREQUISITES"
    payload = reporter.api(
        checkpoint,
        "dataset_payload_listed",
        lambda: list_objects(storage, f"{dataset_uri}/payload"),
        lambda found: f"objects={len(found)}",
    )
    payload_prefix = f"{split_gcs_uri(dataset_uri)[1]}/payload/"
    try:
        files = manifest_files(manifest)
        check_payload(
            files,
            {
                item["name"].removeprefix(payload_prefix): int(item["generation"])
                for item in payload
                if not item["name"].endswith("/")
            },
        )
    except ValueError as exc:
        reporter.assertion(checkpoint, "dataset_payload_matches", False, str(exc))
    reporter.record(
        checkpoint,
        "dataset_payload_matches",
        "PASS",
        f"{len(files)} files match dataset-artifact.json",
    )


def _dataset_fit_checks(
    storage: Any,
    dataset_uri: str,
    cfg: Any,
    files: dict[str, dict[str, Any]],
    reporter: Reporter,
    report_dir: Path,
) -> None:
    """Block a Dataset whose images, annotations, or classes do not fit the recipe.

    Parameters
    ----------
    storage : Any
        Cloud Storage JSON API client.
    dataset_uri : str
        Dataset Artifact URI, without a trailing slash.
    cfg : Any
        Composed recipe.
    files : dict[str, dict[str, Any]]
        Payload files that ``dataset-artifact.json`` lists.
    reporter : Reporter
        Blocking preflight checkpoint recorder.
    report_dir : Path
        Folder that keeps the downloaded class names.
    """
    checkpoint, names_file, names = "GCP_PREREQUISITES", "annotations/names.yaml", None
    if names_file in files:
        generation = files[names_file]["generation"]
        names = reporter.api(
            checkpoint,
            "dataset_class_names_download",
            lambda: download_object(
                storage,
                f"{dataset_uri}/payload/{names_file}#{generation}",
                report_dir / "names.preflight.yaml",
            ),
        ).read_text(encoding="utf-8")
    _record_finding(checkpoint, check_image_files(cfg, files), reporter)
    _record_finding(checkpoint, check_annotation_type(cfg, files), reporter)
    _record_finding(checkpoint, check_dataset_classes(cfg, files, names), reporter)

    sample = sample_box_files(cfg, files)
    if not sample:
        return
    with tempfile.TemporaryDirectory() as folder:
        labels = reporter.api(
            checkpoint,
            "dataset_label_sample_download",
            lambda: [
                download_object(
                    storage,
                    f"{dataset_uri}/payload/{file}#{files[file]['generation']}",
                    Path(folder) / PurePosixPath(file).name,
                )
                for file in sample
            ],
            lambda paths: f"{len(paths)} label files",
        )
        _record_finding(checkpoint, check_box_files(cfg, labels), reporter)


def _recipe_path_checks(
    storage: Any,
    dataset_uri: str,
    cfg: Any,
    files: dict[str, dict[str, Any]],
    reporter: Reporter,
) -> None:
    """Block a recipe whose paths or label file names are not in the Dataset.

    Parameters
    ----------
    storage : Any
        Cloud Storage JSON API client.
    dataset_uri : str
        Dataset Artifact URI, without a trailing slash.
    cfg : Any
        Composed recipe.
    files : dict[str, dict[str, Any]]
        Payload files that ``dataset-artifact.json`` lists.
    reporter : Reporter
        Blocking preflight checkpoint recorder.
    """
    checkpoint = "GCP_PREREQUISITES"
    _record_finding(checkpoint, check_recipe_paths(cfg, files), reporter)
    listed = list_label_files(cfg, files)
    if not listed:
        return
    with tempfile.TemporaryDirectory() as folder:
        labels = reporter.api(
            checkpoint,
            "dataset_label_lists_download",
            lambda: {
                file: download_object(
                    storage,
                    f"{dataset_uri}/payload/{file}#{files[file]['generation']}",
                    Path(folder) / PurePosixPath(file).name,
                )
                for file in listed
            },
            lambda found: f"{len(found)} label lists",
        )
        _record_finding(
            checkpoint, check_label_file_names(cfg, files, labels), reporter
        )


def _variant_fit_check(
    storage: Any,
    dataset_uri: str,
    cfg: Any,
    files: dict[str, dict[str, Any]],
    reporter: Reporter,
    facts: dict[str, Any] | None = None,
    correction: VariantCorrection | None = None,
) -> None:
    """Block a Dataset whose image files break a fact of ``model.details``.

    Only a configured ``train.dataloader`` reads the files as they are. The
    built-in loader resizes and converts them, so this check does not apply to it.
    On a mismatch the run fails, because its Dataset does not fit. With
    ``correction``, preflight first makes a corrected Variant, registers it with
    DVC, publishes it, and creates a run-settings version for it. Without it, the
    detail names the command that does the same by hand.

    Parameters
    ----------
    storage : Any
        Cloud Storage JSON API client.
    dataset_uri : str
        Dataset Artifact URI, without a trailing slash.
    cfg : Any
        Composed recipe.
    files : dict[str, dict[str, Any]]
        Payload files that ``dataset-artifact.json`` lists.
    reporter : Reporter
        Blocking preflight checkpoint recorder.
    facts : dict[str, Any] or None
        Plan facts: ``project_id``, ``run_id``, and ``run_parameter``. Needed with
        ``correction``.
    correction : VariantCorrection or None
        Makes preflight correct the Dataset itself.
    """
    checkpoint, name = "GCP_PREREQUISITES", "dataset_fits_model_files"
    if not loader_reads_file_sizes(cfg):
        reporter.record(
            checkpoint,
            name,
            "PASS",
            "the built-in loader resizes and converts every image",
        )
        return
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        reporter.api(
            checkpoint,
            "dataset_images_download",
            lambda: [
                download_object(
                    storage,
                    f"{dataset_uri}/payload/{file}#{files[file]['generation']}",
                    root / file,
                )
                for file in files
                if file.startswith(("images/", "annotations/"))
            ],
            lambda paths: f"{len(paths)} files",
        )
        mismatches = find_mismatches(cfg.model.details, read_image_measurements(root))
    if not mismatches:
        reporter.record(checkpoint, name, "PASS", "image sizes and channels fit")
        return
    found = "; ".join(f"{m.rule}: {m.images} image(s)" for m in mismatches)
    if correction is not None and facts is not None:
        _correct_variant(storage, dataset_uri, cfg, facts, correction, reporter, found)
    reporter.assertion(
        checkpoint,
        name,
        False,
        f"{found}. Correct and register a Variant with feral-vision/scripts/data/"
        f"make_variant.py {cfg.get('recipe', '<recipe>')} {dataset_uri} <data/name/version>",
    )


def _correct_variant(
    storage: Any,
    dataset_uri: str,
    cfg: Any,
    facts: dict[str, Any],
    correction: VariantCorrection,
    reporter: Reporter,
    found: str,
) -> None:
    """Correct a Dataset, register the Variant with DVC, and re-point the run.

    Always ends the run: the saved plan names the old Dataset, so preflight has
    to be repeated with ``run_id`` set to ``correction.new_run_id``.
    """
    checkpoint, name = "GCP_PREREQUISITES", "dataset_corrected"
    bucket, source_prefix, _ = split_gcs_uri(dataset_uri)
    data_config, version = parse_dataset_artifact_prefix(source_prefix)
    new_prefix = dataset_artifact_prefix(f"{data_config}-fit", version)

    variant_root = correction.dvc_repo / "data" / f"{data_config}-fit" / version

    def publish(root: Path, input_path: Path) -> str:
        from sightkit_learn.data.dataset_artifact import publish_dataset_artifact
        from sightkit_learn.google_cloud import storage_client

        return publish_dataset_artifact(
            storage_client(),
            bucket_name=bucket,
            artifact_prefix=new_prefix,
            payload_root=root,
            input_path=input_path,
            retention_days=365,
        )

    def log_run(record: dict[str, Any]) -> None:
        log_variant_to_mlflow(
            record,
            tracking_uri=cfg.tracking.tracking_uri,
            experiment_name=cfg.tracking.experiment_name,
            run_name=f"variant-{new_prefix}",
        )

    result = reporter.api(
        checkpoint,
        name,
        lambda: correct_published_dataset(
            storage=storage,
            source_uri=dataset_uri,
            details=cfg.model.details,
            variant_root=variant_root,
            model_name=str(cfg.model.architecture.id),
            name=f"correct_{data_config}",
            seed=correction.seed,
            register=register_with_script(
                Path(__file__).resolve().parents[2]
                / "scripts"
                / "data"
                / "register.sh",
                correction.dvc_repo,
            ),
            publish=publish,
            log_run=log_run,
        ),
        lambda made: f"{found}; published {made[0] if made else 'nothing'}",
    )
    if result is None:
        return
    uri, generation = result
    reporter.api(
        checkpoint,
        "run_settings_written",
        lambda: write_run_settings(
            project=str(facts["project_id"]),
            parameter=str(facts["run_parameter"]),
            from_run_id=str(facts["run_id"]),
            new_run_id=correction.new_run_id,
            artifact_prefix=new_prefix,
            manifest_generation=generation,
        ),
        lambda _: f"run_id {correction.new_run_id} names {uri}",
    )
    reporter.assertion(
        checkpoint,
        "rerun_with_corrected_dataset",
        False,
        f"the Dataset was corrected and registered: git add {variant_root}.dvc, then"
        f" repeat preflight with --var run_id={correction.new_run_id}",
    )


def _annotation_checks(cfg: Any, files: Iterable[str], reporter: Reporter) -> None:
    """Check images that have more than one annotation file.

    Blocks when the built-in loader would read two files of one type for an
    image, because it cannot choose. Warns when it ignores the extra files, or
    when the recipe has its own ``train.dataloader``, which must choose.

    Parameters
    ----------
    cfg : Any
        Composed recipe.
    files : Iterable[str]
        Payload files that ``dataset-artifact.json`` lists.
    reporter : Reporter
        Blocking preflight checkpoint recorder.
    """
    checkpoint, name = "GCP_PREREQUISITES", "one_annotation_per_image"
    groups = group_annotation_files(
        path
        for path in map(PurePosixPath, sorted(files))
        if path.parent == PurePosixPath("annotations")
    )
    several = {stem: paths for stem, paths in groups.items() if len(paths) > 1}
    if not several:
        reporter.record(
            checkpoint, name, "PASS", "no image has several annotation files"
        )
        return

    example = ", ".join(path.name for path in next(iter(several.values())))
    found = f"{len(several)} image(s) have several annotation files, such as {example}"
    if cfg.train.dataloader is not None:
        reporter.warning(checkpoint, name, f"{found}; train.dataloader must choose")
        return

    used = used_annotation_types(cfg)
    for paths in several.values():
        kinds = [ANNOTATION_TYPES.get(path.suffix.lower()) for path in paths]
        read = [kind for kind in kinds if used is None or kind in used]
        names = ", ".join(path.name for path in paths)
        if len(read) != len(set(read)):
            reporter.assertion(
                checkpoint,
                name,
                False,
                f"the loader cannot choose between files of one type: {names}",
            )
    kept = (
        "all of them"
        if used is None
        else "only " + " and ".join(kind.__name__ for kind in used)
    )
    reporter.warning(checkpoint, name, f"{found}; the loader reads {kept}")


def _cloud_checks(
    facts: dict[str, Any],
    cfg: Any,
    reporter: Reporter,
    report_dir: Path,
    correction: VariantCorrection | None = None,
) -> None:
    checkpoint = "GCP_PREREQUISITES"
    project = str(facts["project_id"])
    zone = str(facts["zone"])
    crm, compute, iam, registry, storage = reporter.api(
        checkpoint,
        "api_clients",
        lambda: [
            create_service(api, "v1")
            for api in (
                "cloudresourcemanager",
                "compute",
                "iam",
                "artifactregistry",
                "storage",
            )
        ],
        lambda _: "Application Default Credentials",
    )

    def get(name: str, request: Any) -> dict[str, Any]:
        return reporter.api(checkpoint, name, lambda: execute(request))

    get("project_access", crm.projects().get(projectId=project))
    zone_info = get("zone_available", compute.zones().get(project=project, zone=zone))
    reporter.assertion(
        checkpoint,
        "zone_status_up",
        zone_info.get("status") == "UP",
        f"zone status={zone_info.get('status')!r}",
    )
    region = str(zone_info.get("region", "")).rstrip("/").split("/")[-1]

    get(
        "machine_type_available",
        compute.machineTypes().get(
            project=project, zone=zone, machineType=str(facts["machine_type"])
        ),
    )
    get(
        "gpu_type_available",
        compute.acceleratorTypes().get(
            project=project, zone=zone, acceleratorType=str(facts["gpu_type"])
        ),
    )

    network = get(
        "network_exists",
        compute.networks().get(project=project, network=str(facts["network_name"])),
    )
    reporter.assertion(
        checkpoint,
        "network_is_auto_mode",
        network.get("autoCreateSubnetworks") is True,
        f"autoCreateSubnetworks={network.get('autoCreateSubnetworks')!r}",
    )

    get(
        "service_account_exists",
        iam.projects()
        .serviceAccounts()
        .get(name=f"projects/{project}/serviceAccounts/{facts['service_account']}"),
    )

    boot_match = BOOT_IMAGE_PATTERN.search(str(facts["boot_image"]))
    if boot_match is None:
        raise PreflightFailure(
            "resolved boot image is not a concrete Compute Engine image: "
            f"{facts['boot_image']}"
        )
    image_project, image_name = boot_match.groups()
    image_info = get(
        "boot_image_exists",
        compute.images().get(project=image_project, image=image_name),
    )
    reporter.assertion(
        checkpoint,
        "boot_image_family",
        image_info.get("family") == CANONICAL_BOOT_FAMILY,
        f"family={image_info.get('family')!r}",
    )

    images = registry.projects().locations().repositories().dockerImages()
    reporter.api(
        checkpoint,
        "training_image_digest_exists",
        lambda: execute(
            images.get(name=docker_image_name(str(facts["training_image"])))
        ),
    )

    dataset_uri = str(facts["dataset_uri"]).rstrip("/")
    manifest_uri = (
        f"{dataset_uri}/dataset-artifact.json#{facts['dataset_manifest_generation']}"
    )
    manifest_path = report_dir / "dataset-artifact.preflight.json"
    reporter.api(
        checkpoint,
        "dataset_manifest_download",
        lambda: download_object(storage, manifest_uri, manifest_path),
    )
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreflightFailure(
            f"dataset-artifact.json is not valid UTF-8 JSON: {exc}"
        ) from exc
    reporter.assertion(
        checkpoint,
        "dataset_manifest_valid_json_object",
        isinstance(manifest, dict) and bool(manifest),
        f"top-level keys={sorted(manifest) if isinstance(manifest, dict) else 'not-an-object'}",
    )
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    facts["dataset_artifact_sha256"] = manifest_sha256
    reporter.record(checkpoint, "dataset_manifest_sha256", "PASS", manifest_sha256)

    _dataset_payload_checks(storage, dataset_uri, manifest, reporter)
    _annotation_checks(cfg, manifest["files"], reporter)
    _recipe_path_checks(storage, dataset_uri, cfg, manifest["files"], reporter)
    _dataset_fit_checks(
        storage, dataset_uri, cfg, manifest["files"], reporter, report_dir
    )
    _variant_fit_check(
        storage, dataset_uri, cfg, manifest["files"], reporter, facts, correction
    )

    region_info = get(
        "regional_quota_snapshot",
        compute.regions().get(project=project, region=region),
    )
    quotas = region_info.get("quotas", [])
    if not isinstance(quotas, list):
        raise PreflightFailure("regional quota response did not contain a quota list")

    cpu_quota = _standard_quota(quotas, "CPUS")
    if cpu_quota:
        metric, available = cpu_quota
        reporter.assertion(
            checkpoint,
            "cpu_quota_at_least_4",
            available >= 4,
            f"{metric} available={available:g}",
        )
    else:
        reporter.warning(
            checkpoint,
            "cpu_quota_at_least_4",
            "CPUS quota metric was not returned",
        )

    t4_quota = _standard_quota(quotas, "NVIDIA_T4_GPUS")
    if t4_quota:
        metric, available = t4_quota
        reporter.assertion(
            checkpoint,
            "t4_quota_at_least_1",
            available >= 1,
            f"{metric} available={available:g}",
        )
    else:
        reporter.warning(
            checkpoint,
            "t4_quota_at_least_1",
            "NVIDIA_T4_GPUS quota metric was not returned; zonal accelerator availability was verified but allocation can still fail",
        )

    external_ips = _quota_available(quotas, "IN_USE_ADDRESSES")
    if external_ips is not None:
        reporter.assertion(
            checkpoint,
            "external_ip_quota_at_least_1",
            external_ips >= 1,
            f"IN_USE_ADDRESSES available={external_ips:g}",
        )
    else:
        reporter.warning(
            checkpoint,
            "external_ip_quota_at_least_1",
            "IN_USE_ADDRESSES quota metric not returned",
        )

    local_ssd = _standard_quota(quotas, "LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY")
    if local_ssd:
        metric, available = local_ssd
        reporter.assertion(
            checkpoint,
            "local_ssd_quota_at_least_375_gb",
            available >= 375,
            f"{metric} available={available:g} GB",
        )
    else:
        reporter.warning(
            checkpoint,
            "local_ssd_quota_at_least_375_gb",
            "Local SSD quota metric not returned by the regional API; some Local SSD quota is exposed through Cloud Quotas instead",
        )


def _run_id_unused(facts: dict[str, Any], reporter: Reporter) -> None:
    """Fail when any run folder under ``artifact_prefix`` already uses this run ID.

    The bucket layout fixes where a run folder sits, so each check matches
    the run ID only at that exact depth:

    - ``<artifact_prefix>/<recipe>/data/<data config>/<version>/<run_id>``
    - ``<artifact_prefix>/<recipe>/datasets/<source>/<split>/<artifact>/<run_id>``
    - ``<artifact_prefix>/<recipe>/<run_id>``, written before the dataset was in the path

    In ``matchGlob``, ``*`` stops at ``/``, so a folder deeper in the tree
    with the same name as the run ID does not match.
    """
    checkpoint = "RUN_ID_UNUSED"
    run_id = str(facts["run_id"])
    base = str(facts.get("artifact_prefix") or "").rstrip("/")
    if not base:
        raise PreflightFailure(f"{checkpoint}/artifact_prefix missing from the plan")
    _, base_name, _ = split_gcs_uri(base)
    storage = reporter.api(
        checkpoint, "storage_client", lambda: create_service("storage", "v1")
    )
    used = reporter.api(
        checkpoint,
        "run_folders_with_this_id",
        lambda: (
            list_objects(
                storage, base, match_glob=f"{base_name}/*/data/*/*/{run_id}/**"
            )
            + list_objects(
                storage, base, match_glob=f"{base_name}/*/datasets/*/*/*/{run_id}/**"
            )
            + list_objects(storage, base, match_glob=f"{base_name}/*/{run_id}/**")
        ),
    )
    reporter.assertion(
        checkpoint,
        "run_id_unused",
        not used,
        f"run_id={run_id}; objects already under a run folder with this ID: "
        f"{len(used)}. Choose a new run_id.",
    )


def _artifact_write_probe(facts: dict[str, Any], reporter: Reporter) -> None:
    checkpoint = "ARTIFACT_WRITE_PROBE"
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as handle:
        handle.write("feral-vision terraform preflight probe\n")
        local_path = Path(handle.name)
    remote = (
        f"{str(facts['run_artifact_uri']).rstrip('/')}/_preflight/"
        f"write-probe-{uuid4().hex}.txt"
    )
    try:
        storage = reporter.api(
            checkpoint, "storage_client", lambda: create_service("storage", "v1")
        )
        reporter.api(
            checkpoint,
            "artifact_prefix_write",
            lambda: upload_file(storage, local_path, remote),
        )
        reporter.api(
            checkpoint,
            "artifact_prefix_cleanup",
            lambda: delete_object(storage, remote),
        )
    finally:
        local_path.unlink(missing_ok=True)


def _write_deployment_manifest(
    report_dir: Path,
    plan_path: Path,
    facts: dict[str, Any],
    reporter: Reporter,
) -> None:
    checkpoint = "DEPLOYMENT_MANIFEST"
    plan_sha256 = _sha256(plan_path)
    manifest = {
        "schema_version": 1,
        "status": "ready-for-apply",
        "created_at": datetime.now(UTC).isoformat(),
        "terraform_plan": str(plan_path.resolve()),
        "terraform_plan_sha256": plan_sha256,
        **facts,
    }
    manifest_path = report_dir / "deployment-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    reporter.record(
        checkpoint,
        "saved_plan_manifest",
        "PASS",
        f"{manifest_path} plan_sha256={plan_sha256}",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for deployment preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--terraform-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "training_vm",
    )
    conf_dir = Path(__file__).resolve().parents[2] / "conf"
    parser.add_argument(
        "--config-name",
        required=True,
        choices=[path.stem for path in sorted(conf_dir.glob("runs/*.yaml"))],
        help="Run Recipe to train: its file name in conf/runs/ without .yaml.",
    )
    parser.add_argument("--var-file", type=Path)
    parser.add_argument("--var", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "reports"
            / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        ),
    )
    parser.add_argument(
        "--variant-dvc-repo",
        type=Path,
        help=(
            "DVC repository. With it, preflight corrects a Dataset whose image files"
            " break model.details, registers the Variant, and creates a run-settings"
            " version. The run then fails until repeated with --variant-run-id."
        ),
    )
    parser.add_argument(
        "--variant-run-id",
        help="run_id of the new run-settings version. Required with --variant-dvc-repo.",
    )
    parser.add_argument("--variant-seed", type=int, default=0)
    parser.add_argument(
        "--skip-write-probe",
        action="store_true",
        help="Skip the reversible artifact-prefix write/delete probe.",
    )
    args = parser.parse_args()
    if args.variant_dvc_repo and not args.variant_run_id:
        parser.error("--variant-dvc-repo needs --variant-run-id")
    return args


def main() -> int:
    """Run deployment preflight checks and return a process exit code."""
    args = parse_args()
    reporter = Reporter()
    report_dir = args.report_dir.resolve()
    repository_root = Path(__file__).resolve().parents[2]
    metadata: dict[str, Any] = {
        "terraform_dir": str(args.terraform_dir.resolve()),
        "report_dir": str(report_dir),
        "var_file": str(args.var_file.resolve()) if args.var_file else None,
        "cli_variable_names": [value.split("=", 1)[0] for value in args.var],
    }

    try:
        env_path = repository_root.parent / ".env.local"
        settings = dotenv_values(env_path, interpolate=False)
        bucket_uri = settings.get("TRAINING_DATA_BUCKET_URI")
        if not bucket_uri or not re.fullmatch(
            r"gs://[a-z0-9][a-z0-9._-]+[a-z0-9]/?", bucket_uri
        ):
            raise PreflightFailure(
                "TRAINING_DATA_BUCKET_URI in .env.local must be a gs:// bucket URI without an object path"
            )
        dataset_bucket = bucket_uri.removeprefix("gs://").rstrip("/")
        reporter.secrets = (bucket_uri, dataset_bucket)
        output_uri = settings.get("TRAINING_OUTPUT_BUCKET_URI")
        if not output_uri or not re.fullmatch(
            r"gs://[a-z0-9][a-z0-9._-]+[a-z0-9]/?", output_uri
        ):
            raise PreflightFailure(
                "TRAINING_OUTPUT_BUCKET_URI in .env.local must be a gs:// bucket URI without an object path"
            )
        output_bucket = output_uri.removeprefix("gs://").rstrip("/")
        reporter.secrets += (output_uri, output_bucket)
        artifact_prefix = f"{output_uri.rstrip('/')}/runs"
        reporter.record(
            "LOCAL_TOOLING",
            "output_bucket_source",
            "PASS",
            "TRAINING_OUTPUT_BUCKET_URI from repository .env.local; outputs under runs/; value redacted",
        )
        reporter.record(
            "LOCAL_TOOLING",
            "dataset_bucket_source",
            "PASS",
            "TRAINING_DATA_BUCKET_URI from repository .env.local; gs:// removed; value redacted",
        )
        checkpoint = "LOCAL_TOOLING"
        location = shutil.which("terraform")
        reporter.assertion(
            checkpoint,
            "terraform_installed",
            location is not None,
            f"terraform={location}",
        )
        reporter.command(checkpoint, "terraform_version", ["terraform", "version"])
        # Terraform's Google provider and the API checks below both use ADC.
        reporter.api(
            checkpoint,
            "application_default_credentials",
            lambda: google.auth.default(scopes=[CLOUD_PLATFORM])[0],
            lambda credentials: type(credentials).__name__,
        )

        _repository_checks(repository_root, reporter)
        cfg = _recipe_checks(repository_root, args.config_name, reporter)

        terraform_dir = args.terraform_dir.resolve()
        reporter.assertion(
            "STATIC_TERRAFORM",
            "terraform_dir_exists",
            terraform_dir.is_dir(),
            str(terraform_dir),
        )
        reporter.command(
            "STATIC_TERRAFORM",
            "fmt_check",
            ["terraform", f"-chdir={terraform_dir}", "fmt", "-check", "-recursive"],
        )
        reporter.command(
            "STATIC_TERRAFORM",
            "init",
            [
                "terraform",
                f"-chdir={terraform_dir}",
                "init",
                "-input=false",
                "-reconfigure",
            ],
        )
        reporter.command(
            "STATIC_TERRAFORM",
            "validate",
            ["terraform", f"-chdir={terraform_dir}", "validate"],
        )

        report_dir.mkdir(parents=True, exist_ok=True)
        plan_path = report_dir / "deployment.tfplan"
        plan_json_path = report_dir / "deployment-plan.json"
        plan_cmd = [
            "terraform",
            f"-chdir={terraform_dir}",
            "plan",
            "-input=false",
            "-lock-timeout=30s",
            f"-out={plan_path}",
        ]
        if args.var_file:
            plan_cmd.append(f"-var-file={args.var_file.resolve()}")
        for value in args.var:
            plan_cmd.extend(["-var", value])
        plan_cmd.extend(["-var", f"run_config_name={args.config_name}"])
        plan_cmd.extend(["-var", f"bucket_name={dataset_bucket}"])
        plan_cmd.extend(["-var", f"artifact_prefix={artifact_prefix}"])
        reporter.command("TERRAFORM_PLAN", "saved_plan", plan_cmd)
        shown = reporter.command(
            "TERRAFORM_PLAN",
            "plan_json",
            [
                "terraform",
                f"-chdir={terraform_dir}",
                "show",
                "-json",
                str(plan_path),
            ],
        )
        plan_json_path.write_text(shown.stdout)
        plan = json.loads(shown.stdout)
        facts = _plan_checks(plan, reporter)
        metadata.update(facts)

        correction = (
            VariantCorrection(
                dvc_repo=args.variant_dvc_repo.resolve(),
                new_run_id=args.variant_run_id,
                seed=args.variant_seed,
            )
            if args.variant_dvc_repo
            else None
        )
        _cloud_checks(facts, cfg, reporter, report_dir, correction)
        metadata.update(facts)
        _run_id_unused(facts, reporter)

        if args.skip_write_probe:
            reporter.warning(
                "ARTIFACT_WRITE_PROBE",
                "artifact_prefix_write",
                "skipped by operator",
            )
        else:
            _artifact_write_probe(facts, reporter)

        _write_deployment_manifest(report_dir, plan_path, facts, reporter)
        reporter.record(
            "SUMMARY",
            "deployment_preflight",
            "PASS",
            "all blocking checks passed; apply only the saved plan named in deployment-manifest.json",
        )
        return_code = 0
    except (PreflightFailure, json.JSONDecodeError, OSError) as exc:
        reporter.record("SUMMARY", "deployment_preflight", "FAIL", str(exc))
        return_code = 1
    finally:
        reporter.write(report_dir, metadata)
        print(f"Reports: {report_dir}", flush=True)

    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
