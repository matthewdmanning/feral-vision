"""Correct a Dataset to fit its model, register the result with DVC, and publish it.

DVC records the modification: the new Dataset Variant gets a ``.dvc`` file, and
the published manifest links to it. Run this on a CPU machine; GPU training reads
only the published manifest. Registration and publication are passed in, so the
steps are tested with local stand-ins.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

import yaml

from sightkit_learn.data.augmentations import materialize_detection_variant
from sightkit_learn.data.image_measurements import read_image_measurements
from sightkit_learn.data.variant_correction import (
    CORRECTION_KINDS,
    derive_correction,
    find_mismatches,
)

Register = Callable[[Path], None]
Publish = Callable[[Path, Path], str]
LogRun = Callable[[dict[str, Any]], None]


def dvc_md5(variant_root: Path) -> str:
    """Use this function to read the DVC hash of a registered Dataset root.

    Raises
    ------
    FileNotFoundError
        If the root has no sibling ``.dvc`` file, so it was not registered.
    """
    record = Path(f"{variant_root}.dvc")
    outs = yaml.safe_load(record.read_text())["outs"]
    return str(outs[0]["md5"])


def correct_and_register(
    *,
    source_root: Path,
    source_artifact_uri: str,
    source_manifest: dict[str, Any],
    details: Any,
    variant_root: Path,
    input_path: Path,
    model_name: str,
    name: str,
    seed: int,
    register: Register,
    publish: Publish,
    log_run: LogRun,
    kinds: Collection[str] = CORRECTION_KINDS,
) -> str | None:
    """Use this function to make, register, and publish a corrected Dataset Variant.

    The sizes and channels that the model states in ``details`` are compared with
    the images of ``source_root``. A fitting Dataset changes nothing. Otherwise the
    derived augmentation makes ``variant_root``, which must then fit; if it does
    not, nothing is registered or published. DVC registration comes before
    publication, and the manifest links to it.

    Parameters
    ----------
    source_root : Path
        Source Dataset with ``images/`` and YOLO ``annotations/``.
    source_artifact_uri : str
        Published Artifact that ``source_root`` came from.
    source_manifest : dict[str, Any]
        Its ``dataset-artifact.json``; ``files`` is not copied.
    details : Any
        ``model.details`` of the Run Recipe's model.
    variant_root : Path
        Empty folder for the new Dataset.
    input_path : Path
        Where to write ``dataset-input.json`` for the publisher.
    model_name : str
        Model config that stated the requirements, recorded as lineage.
    name, seed : str, int
        Name and seed of the derived augmentation, recorded with the Variant.
    register : Callable[[Path], None]
        Registers a Dataset root with DVC, such as ``scripts/data/register.sh``.
    publish : Callable[[Path, Path], str]
        Publishes ``(variant_root, input_path)`` and returns the Artifact URI.
    log_run : Callable[[dict[str, Any]], None]
        Records the lineage in MLflow.
    kinds : Collection[str]
        Which corrections are enabled.

    Returns
    -------
    str or None
        URI of the new Artifact, or ``None`` when the source already fits.

    Raises
    ------
    ValueError
        If the corrected Dataset still breaks a model fact.
    """
    measurements = read_image_measurements(source_root)
    correction = derive_correction(
        details, measurements, name=name, seed=seed, kinds=kinds
    )
    if correction is None:
        return None
    materialize_detection_variant(
        source_root, variant_root, correction["ops"], seed=correction["seed"]
    )
    remaining = find_mismatches(details, read_image_measurements(variant_root), kinds)
    if remaining:
        raise ValueError(
            "the correction does not fit the model: "
            + "; ".join(f"{m.rule}: {m.images} image(s)" for m in remaining)
        )

    register(variant_root)
    lineage = {
        key: value for key, value in source_manifest.items() if key != "files"
    } | {
        "source_artifact_uri": source_artifact_uri,
        "dvc": {"md5": dvc_md5(variant_root)},
        "correction": {
            **correction,
            "model": model_name,
            "mismatches": [
                {"rule": m.rule, "images": m.images}
                for m in find_mismatches(details, measurements, kinds)
            ],
        },
    }
    input_path.write_text(json.dumps(lineage, indent=2, sort_keys=True) + "\n")
    uri = publish(variant_root, input_path)
    log_run({**lineage, "artifact_uri": uri})
    return uri


def register_with_script(script: Path, cwd: Path) -> Register:
    """Use this function to register Dataset roots with ``scripts/data/register.sh``."""
    import subprocess

    def register(root: Path) -> None:
        subprocess.run(
            ["bash", str(script), str(root)],
            cwd=cwd,
            check=True,
            env=os.environ.copy(),
        )

    return register


def loader_reads_file_sizes(cfg: Any) -> bool:
    """Use this function to tell whether image file sizes reach the model.

    The built-in loader resizes every image to ``data.image_size`` and converts it
    to ``model.details.in_channels``, so the sizes and channels in the files do
    not matter to it. A configured ``train.dataloader`` reads the files itself.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train``.
    """
    return getattr(cfg.train, "dataloader", None) is not None


def run_settings_for_variant(
    settings: Mapping[str, Any], artifact_prefix: str, manifest_generation: int | str
) -> dict[str, Any]:
    """Use this function to point a run's settings at a new Dataset Artifact.

    Parameters
    ----------
    settings : Mapping[str, Any]
        The Parameter Manager version of the run: ``training_image``,
        ``dataset_artifact_prefix``, and ``dataset_manifest_generation``.
    artifact_prefix : str
        ``data/<data config>/<version>`` of the new Artifact.
    manifest_generation : int or str
        Generation of the new ``dataset-artifact.json``. Kept as digits in a string.

    Returns
    -------
    dict[str, Any]
        A copy of ``settings`` with the Dataset replaced.

    Raises
    ------
    KeyError
        If ``settings`` lacks a key that a run needs.
    """
    for key in (
        "training_image",
        "dataset_artifact_prefix",
        "dataset_manifest_generation",
    ):
        settings[key]
    return {
        **settings,
        "dataset_artifact_prefix": artifact_prefix,
        "dataset_manifest_generation": str(manifest_generation),
    }


def correct_published_dataset(
    *,
    storage: Any,
    source_uri: str,
    details: Any,
    variant_root: Path,
    model_name: str,
    name: str,
    seed: int,
    register: Register,
    publish: Publish,
    log_run: LogRun,
    kinds: Collection[str] = CORRECTION_KINDS,
) -> tuple[str, int] | None:
    """Use this function to correct a published Dataset Artifact and publish the Variant.

    Parameters
    ----------
    storage : Any
        Cloud Storage JSON API client from ``google_cloud.create_service``.
    source_uri : str
        Published Artifact to correct, without a trailing slash.
    details, variant_root, model_name, name, seed, register, publish, log_run, kinds
        As in :func:`correct_and_register`.

    Returns
    -------
    tuple[str, int] or None
        The new Artifact URI and the generation of its ``dataset-artifact.json``,
        or ``None`` when the Dataset already fits.
    """
    import tempfile

    from sightkit_learn.google_cloud import (
        download_object,
        download_prefix,
        get_object,
    )

    source_uri = source_uri.rstrip("/")
    with tempfile.TemporaryDirectory() as workspace:
        workspace = Path(workspace)
        download_prefix(storage, f"{source_uri}/payload", workspace / "source")
        manifest = download_object(
            storage, f"{source_uri}/dataset-artifact.json", workspace / "manifest.json"
        )
        uri = correct_and_register(
            source_root=workspace / "source",
            source_artifact_uri=source_uri,
            source_manifest=json.loads(manifest.read_text()),
            details=details,
            variant_root=variant_root,
            input_path=workspace / "dataset-input.json",
            model_name=model_name,
            name=name,
            seed=seed,
            register=register,
            publish=publish,
            log_run=log_run,
            kinds=kinds,
        )
    if uri is None:
        return None
    generation = int(get_object(storage, f"{uri}/dataset-artifact.json")["generation"])
    return uri, generation


def log_variant_to_mlflow(
    record: Mapping[str, Any], *, tracking_uri: str, experiment_name: str, run_name: str
) -> None:
    """Use this function to record how a Variant was made, with its DVC version.

    Parameters
    ----------
    record : Mapping[str, Any]
        The lineage that :func:`correct_and_register` passes to ``log_run``.
    tracking_uri, experiment_name : str
        MLflow tracking settings of the recipe.
    run_name : str
        Name of the MLflow run.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    correction = record["correction"]
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "source_artifact_uri": record["source_artifact_uri"],
                "model": correction["model"],
                "seed": correction["seed"],
                "operations": json.dumps(correction["ops"]),
                "mismatches": json.dumps(correction["mismatches"]),
            }
        )
        mlflow.set_tags(
            {"dvc_md5": record["dvc"]["md5"], "artifact_uri": record["artifact_uri"]}
        )


def write_run_settings(
    *,
    project: str,
    parameter: str,
    from_run_id: str,
    new_run_id: str,
    artifact_prefix: str,
    manifest_generation: int,
) -> None:
    """Use this function to create a run-settings version that names a new Artifact.

    The new Parameter Manager version copies the settings of ``from_run_id`` and
    replaces the Dataset prefix and manifest generation.
    """
    import base64

    from sightkit_learn.google_cloud import create_service, execute, render_parameter

    old = yaml.safe_load(render_parameter(project, parameter, from_run_id))
    new = run_settings_for_variant(old, artifact_prefix, manifest_generation)
    versions = (
        create_service("parametermanager", "v1")
        .projects()
        .locations()
        .parameters()
        .versions()
    )
    execute(
        versions.create(
            parent=f"projects/{project}/locations/global/parameters/{parameter}",
            parameterVersionId=new_run_id,
            body={
                "payload": {
                    "data": base64.b64encode(yaml.safe_dump(new).encode()).decode()
                }
            },
        )
    )
