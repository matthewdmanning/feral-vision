"""Cloud Storage object prefixes named after Hydra configuration.

Every prefix follows ``<config group>/<config name>/<instance>``. The first
folder is the Hydra config group under ``feral-vision/conf/`` and the second
is the YAML file name in that group without ``.yaml``. Searching the repository
for a config name therefore finds both the config file and the bucket paths it
produces. ``docs/agents/bucket-layout.md`` describes the full layout.
"""

from __future__ import annotations

import re

ACQUISITION_GROUP = "acquisition"
DATA_GROUP = "data"
MODEL_GROUP = "model"
RUNS_GROUP = "runs"
DVC_REMOTE_FOLDER = "dvc"
LEGACY_DATASETS_FOLDER = "datasets"

_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def acquisition_source_prefix(config_name: str) -> str:
    """Use this function to name where an acquisition config's raw sources are kept.

    Parameters
    ----------
    config_name : str
        File name of ``conf/acquisition/<config_name>.yaml`` without ``.yaml``.

    Returns
    -------
    str
        Object prefix ``acquisition/<config_name>`` inside the dataset bucket.
    """
    return f"{ACQUISITION_GROUP}/{_segment(config_name, 'acquisition config name')}"


def dataset_artifact_prefix(data_config: str, version: str) -> str:
    """Use this function to name one immutable Dataset Artifact version.

    Parameters
    ----------
    data_config : str
        File name of ``conf/data/<data_config>.yaml`` without ``.yaml``.
    version : str
        New label for this publication, such as ``v1`` or ``2026-12-17``.

    Returns
    -------
    str
        Object prefix ``data/<data_config>/<version>`` inside the dataset bucket.
    """
    return "/".join(
        (
            DATA_GROUP,
            _segment(data_config, "data config name"),
            _segment(version, "Dataset Artifact version"),
        )
    )


def parse_dataset_artifact_prefix(prefix: str) -> tuple[str, str]:
    """Use this function to read the data config name and version from a prefix.

    Parameters
    ----------
    prefix : str
        Dataset Artifact prefix; surrounding slashes are ignored.

    Returns
    -------
    tuple of str
        The data config name and the version.

    Raises
    ------
    ValueError
        If the prefix is not ``data/<data config name>/<version>``.
    """
    parts = prefix.strip("/").split("/")
    if len(parts) != 3 or parts[0] != DATA_GROUP:
        raise ValueError(
            "Dataset Artifact prefix must be data/<data config name>/<version>"
        )
    return (
        _segment(parts[1], "data config name"),
        _segment(parts[2], "Dataset Artifact version"),
    )


def model_checkpoint_name(model_config: str, checkpoint: str) -> str:
    """Use this function to name a staged starting checkpoint for a model config.

    Parameters
    ----------
    model_config : str
        File name of ``conf/model/<model_config>.yaml`` without ``.yaml``.
    checkpoint : str
        Checkpoint file name, such as ``yolo11n.pt``.

    Returns
    -------
    str
        Object name ``model/<model_config>/<checkpoint>`` inside the dataset bucket.
    """
    return "/".join(
        (
            MODEL_GROUP,
            _segment(model_config, "model config name"),
            _segment(checkpoint, "checkpoint file name"),
        )
    )


def run_prefix(runs_config: str, dataset_prefix: str, run_id: str) -> str:
    """Use this function to name the output folder of one run of a run recipe.

    The dataset's own prefix sits between the recipe and the run ID, so runs of
    one recipe on different datasets, or on different versions of one dataset,
    land in different folders. Searching for a dataset prefix such as
    ``data/atrw_reid/v1`` finds both the dataset and every run trained on it.

    Parameters
    ----------
    runs_config : str
        File name of ``conf/runs/<runs_config>.yaml`` without ``.yaml``.
    dataset_prefix : str
        Dataset Artifact prefix the run trained on: ``data/<data config>/<version>``
        or an earlier ``datasets/...`` prefix. Surrounding slashes are ignored.
    run_id : str
        Unique ID of this run.

    Returns
    -------
    str
        Object prefix ``runs/<runs_config>/<dataset_prefix>/<run_id>`` inside the
        output bucket.

    Raises
    ------
    ValueError
        If a name is not one safe folder name, or the dataset prefix is neither
        ``data/<data config>/<version>`` nor ``datasets/<one or more folders>``.
    """
    return "/".join(
        (
            RUNS_GROUP,
            _segment(runs_config, "runs config name"),
            _dataset_folders(dataset_prefix),
            _segment(run_id, "run ID"),
        )
    )


def _dataset_folders(prefix: str) -> str:
    """Use this function to check a Dataset Artifact prefix used inside a run path.

    Parameters
    ----------
    prefix : str
        ``data/<data config>/<version>`` or an earlier ``datasets/...`` prefix.

    Returns
    -------
    str
        The prefix without surrounding slashes.

    Raises
    ------
    ValueError
        If the prefix has another shape or a folder name is unsafe.
    """
    parts = prefix.strip("/").split("/")
    if parts[0] == DATA_GROUP:
        data_config, version = parse_dataset_artifact_prefix(prefix)
        return f"{DATA_GROUP}/{data_config}/{version}"
    if parts[0] == LEGACY_DATASETS_FOLDER and len(parts) > 1:
        return "/".join(_segment(part, "dataset folder name") for part in parts)
    raise ValueError(
        "dataset prefix must be data/<data config name>/<version> "
        "or an earlier datasets/... prefix"
    )


def _segment(value: str, label: str) -> str:
    """Use this function to reject names that cannot be one folder name.

    Parameters
    ----------
    value : str
        Candidate folder name.
    label : str
        What the name is, used in the error message.

    Returns
    -------
    str
        The unchanged name.

    Raises
    ------
    ValueError
        If the name is empty, starts with punctuation, or contains a slash,
        a space, or another character outside letters, digits, ``.``, ``_``
        and ``-``.
    """
    if not _SEGMENT.fullmatch(value):
        raise ValueError(
            f"{label} must start with a letter or digit and use only letters, "
            f"digits, '.', '_' or '-': {value!r}"
        )
    return value
