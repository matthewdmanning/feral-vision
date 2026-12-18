"""MLflow-backed model-definition registration with an offline replay journal."""

from __future__ import annotations

import importlib
import json
import tempfile
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from torch import nn

from sightkit_learn.models.ModelProperties import ModelProperties
from sightkit_learn.tasks import CVTask
from sightkit_learn.utils import get_logger

logger = get_logger(__name__)
_OFFLINE_REGISTRY_PATH = (
    Path(tempfile.gettempdir()) / "feral-vision-mlflow-registry.json"
)
_CONFIG_TAG = "feral_vision.model_config"
_TASK_TAG = "feral_vision.cv_task"
# Tag written before the cv_task rename; still read for existing models.
_LEGACY_TASK_TAG = "feral_vision.model_outputs"
_METADATA_TAG = "feral_vision.model_metadata"


def register(name: str, task: str | list[str] | tuple[str, ...] | None = None):
    """Mark an in-repository ``nn.Module`` as constructible from its config.

    Parameters
    ----------
    name : str
        Model name that the model inspector's ``get_model`` answers to.
    task : str or list[str], optional
        The model's ``cv_task`` values: the same ``CVTask`` set every model
        source reports, as strings such as ``"classification"`` or members such
        as ``CVTask.DETECTION``. The model inspector reads them from the code,
        so write them literally. Invalid values fail when the module is imported.
    """
    tasks = [task] if isinstance(task, str) else list(task or [])
    valid = [member.value for member in CVTask]
    for value in tasks:
        if value not in valid:
            raise ValueError(
                f"invalid task {value!r} for model {name!r}; valid cv_task values: "
                + ", ".join(valid)
            )

    def decorator(cls: type) -> type:
        return cls

    return decorator


def _load_offline_registry() -> dict[str, dict[str, Any]]:
    if not _OFFLINE_REGISTRY_PATH.exists():
        return {}
    return json.loads(_OFFLINE_REGISTRY_PATH.read_text())


def _write_offline_registry(registry: dict[str, dict[str, Any]]) -> None:
    _OFFLINE_REGISTRY_PATH.write_text(json.dumps(registry, indent=2, sort_keys=True))


def _entry(
    cfg: DictConfig, properties: ModelProperties, metadata: dict | None = None
) -> dict[str, Any]:
    return {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "cv_task": [task.value for task in properties.cv_task],
        "metadata": metadata or {},
    }


def _mlflow_client():
    import mlflow

    tracking_uri = mlflow.get_tracking_uri()
    if tracking_uri.startswith(("file:", "sqlite:")):
        raise ConnectionError("MLflow cloud tracking is not configured")
    return mlflow.tracking.MlflowClient()


def _store_in_mlflow(name: str, entry: dict[str, Any]) -> None:
    client = _mlflow_client()
    tags = {
        _CONFIG_TAG: json.dumps(entry["config"], sort_keys=True),
        _TASK_TAG: json.dumps(entry["cv_task"]),
        _METADATA_TAG: json.dumps(entry["metadata"], sort_keys=True),
    }
    try:
        client.create_registered_model(name, tags=tags)
    except Exception:
        client.get_registered_model(name)
        for key, value in tags.items():
            client.set_registered_model_tag(name, key, value)


def _flush_offline_registry() -> None:
    offline = _load_offline_registry()
    for name, entry in list(offline.items()):
        _store_in_mlflow(name, entry)
        del offline[name]
    _write_offline_registry(offline)


def _store_or_journal(name: str, entry: dict[str, Any]) -> None:
    try:
        _flush_offline_registry()
        _store_in_mlflow(name, entry)
    except Exception:
        offline = _load_offline_registry()
        offline[name] = entry
        _write_offline_registry(offline)
        logger.warning(
            "MLflow model registry is unavailable; queued %s in %s",
            name,
            _OFFLINE_REGISTRY_PATH,
        )


def _entry_from_mlflow(name: str) -> dict[str, Any]:
    registered_model = _mlflow_client().get_registered_model(name)
    tags = dict(registered_model.tags)
    task_tag = _TASK_TAG if _TASK_TAG in tags else _LEGACY_TASK_TAG
    if _CONFIG_TAG not in tags or task_tag not in tags:
        raise KeyError(f"model {name!r} has no Feral Vision definition metadata")
    return {
        "config": json.loads(tags[_CONFIG_TAG]),
        "cv_task": json.loads(tags[task_tag]),
        "metadata": json.loads(tags.get(_METADATA_TAG, "{}")),
    }


def _load_entry(name: str) -> dict[str, Any]:
    try:
        _flush_offline_registry()
        return _entry_from_mlflow(name)
    except Exception:
        offline = _load_offline_registry()
        if name not in offline:
            raise KeyError(
                f"model {name!r} is unavailable in MLflow or the offline journal"
            )
        return offline[name]


def registered_config(name: str) -> DictConfig:
    """Return a registered model's static configuration from MLflow or the journal."""
    return OmegaConf.create(_load_entry(name)["config"])


def model_builder(cfg: DictConfig, *, task: str | None = None) -> nn.Module:
    """Build an ``nn.Module`` from its configured architecture source."""
    if cfg.architecture.source == "local":
        return _build_local(cfg)
    adapter = get_adapter(cfg.architecture.source)
    if cfg.architecture.source == "hf_hub" and task is not None:
        return adapter.fetch(cfg, task=task)
    return adapter.fetch(cfg)


def _build_local(cfg: DictConfig) -> nn.Module:
    """Instantiate an in-repository architecture from its required location."""
    module_path, _, class_name = cfg.architecture.location.rpartition(".")
    cls = getattr(importlib.import_module(module_path), class_name)
    if hasattr(cls, "from_config"):
        return cls.from_config(cfg)
    from hydra.utils import instantiate

    return instantiate(
        {"_target_": cfg.architecture.location, **cfg.architecture.get("kwargs", {})}
    )


def register_model(
    name: str,
    cfg: DictConfig,
    properties: ModelProperties,
    metadata: dict | None = None,
) -> None:
    """Register static model-definition metadata in MLflow or queue it offline."""
    _store_or_journal(name, _entry(cfg, properties, metadata))


def load_model_registry(name: str) -> ModelProperties:
    """Read registered model outputs from MLflow or the offline journal."""
    entry = _load_entry(name)
    return ModelProperties(
        cv_task=[
            CVTask(task)
            for task in entry.get("cv_task", entry.get("model_outputs", []))
        ]
    )


def get_adapter(source: str):
    """Return the ``SourceAdapter`` registered for ``source``."""
    return _get_adapter(source)


def _get_adapter(source: str):
    import importlib.util

    from sightkit_learn.models.sources.SourceAdapter import SourceAdapter

    sources_dir = Path(__file__).parent / "sources"
    for file_path in sorted(sources_dir.glob("*Adapter.py")):
        spec = importlib.util.spec_from_file_location(file_path.stem, file_path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if getattr(module, "SOURCE_KEY", None) != source:
            continue
        for name in dir(module):
            candidate = getattr(module, name)
            if (
                isinstance(candidate, type)
                and issubclass(candidate, SourceAdapter)
                and candidate is not SourceAdapter
            ):
                return candidate()
    raise KeyError(
        f"no adapter for source {source!r}; add SOURCE_KEY = {source!r} to {sources_dir}"
    )
