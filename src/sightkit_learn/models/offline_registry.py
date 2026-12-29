"""Model definitions gathered during prep, independent of MLflow tracking."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

from sightkit_learn.config.schema import ModelConfig
from sightkit_learn.models.ModelProperties import ModelProperties
from sightkit_learn.tasks import CVTask


def model_definition(config: dict, cv_task: list[str], metadata: dict) -> dict:
    """Use this function to validate gathered information before saving a prep definition."""
    cfg = OmegaConf.merge(OmegaConf.structured(ModelConfig), config)
    resolved = cast(
        dict[str, Any],
        OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=True, enum_to_str=True
        ),
    )
    # A fact the provider does not state, such as an input size, is left out
    # rather than written as null; loading merges the schema's None back in.
    if resolved.get("details") is not None:
        resolved["details"] = {
            key: value
            for key, value in resolved["details"].items()
            if value is not None
        }
    for field in ("source", "id", "location"):
        if (
            not isinstance(resolved["architecture"][field], str)
            or not resolved["architecture"][field].strip()
        ):
            raise ValueError(f"architecture.{field} must be a nonempty string")
    return {
        "config": resolved,
        "cv_task": [CVTask(task).value for task in cv_task],
        "metadata": metadata,
    }


def save_model_definition(
    path: Path, name: str, entry: dict, *, overwrite: bool = False
) -> dict:
    """Use this function to preserve a validated prep definition in the offline JSON registry."""
    if not name.strip():
        raise ValueError("model name must be nonempty")
    entry = model_definition(**entry)
    registry = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if name in registry and not overwrite:
        raise ValueError(
            f"model {name!r} already exists; set overwrite=True to replace it"
        )
    registry[name] = entry
    payload = json.dumps(registry, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return entry


_CONFIG_HEADER = """# Written by the model inspector's save_model. details leaves out what the provider
# does not state; read_from names its sources. output_size sets the training head.
defaults:
  - model_schema
  - _self_

"""


def write_model_config(
    conf_dir: Path, name: str, config: dict, *, overwrite: bool = False
) -> Path:
    """Use this function to store a validated model definition as a Hydra model config YAML.

    Parameters
    ----------
    conf_dir : Path
        The ``model`` config group directory, such as ``feral-vision/conf/model``.
    name : str
        Config name; the file is ``<name>.yaml`` and is selected with ``model=<name>``.
    config : dict
        A ``ModelConfig``-shaped definition, validated before writing.
    overwrite : bool
        Replace an existing file. Defaults to False.
    """
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"invalid model config name {name!r}")
    resolved = model_definition(config, [], {})["config"]
    path = conf_dir / f"{name}.yaml"
    if path.exists() and not overwrite:
        raise ValueError(f"{path} already exists; set overwrite=True to replace it")
    payload = _CONFIG_HEADER + OmegaConf.to_yaml(OmegaConf.create(resolved))
    conf_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=conf_dir, delete=False, suffix=".tmp"
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def load_model_definition(
    path: Path, name: str
) -> tuple[DictConfig, ModelProperties, dict]:
    """Use this function to recover prep information and its Hydra configuration without a provider call."""
    registry = json.loads(path.read_text(encoding="utf-8"))
    entry = registry[name]
    # Entries saved before the cv_task rename name the field model_outputs, and
    # the oldest kept provider metadata beside config and that field.
    tasks = entry.get("cv_task", entry.get("model_outputs", []))
    metadata = entry.get(
        "metadata",
        {
            key: value
            for key, value in entry.items()
            if key not in {"config", "cv_task", "model_outputs"}
        },
    )
    return (
        OmegaConf.create(entry["config"]),
        ModelProperties(cv_task=[CVTask(task) for task in tasks]),
        metadata,
    )
