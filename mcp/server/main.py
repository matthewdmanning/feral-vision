"""Model inspector MCP server for feral-vision.

Tools:
  inspect_model     — gather provider information and a Hydra model configuration
  list_models       — discover model identifiers through any registered provider
  save_model        — save gathered information to the offline prep registry
  get_model         — retrieve offline information and its Hydra YAML
  list_adapters     — scan sources/ for registered SOURCE_KEY adapters

Provider libraries may print to stdout. While serving, the MCP 2 stdio
transport points fd 1 at stderr, so that output cannot reach the protocol
stream. Tools run on worker threads, so do not swap ``sys.stdout`` per call.
"""

from __future__ import annotations

import ast
import difflib
import importlib.util
import json
import os
import sys
from pathlib import Path
from itertools import islice
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", ".")).resolve()
SOURCES_DIR = PROJECT_ROOT / "src" / "sightkit_learn" / "models" / "sources"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sightkit_learn.tasks import CVTask  # noqa: E402

mcp = MCPServer("model-inspector")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_adapters() -> dict[str, Path]:
    """Use this function to discover all registered source adapters by scanning SOURCES_DIR.

    Returns
    -------
    dict[str, Path]
        Mapping of SOURCE_KEY string to adapter file path for every ``*Adapter.py``
        file that defines a ``SOURCE_KEY`` module-level constant.
    """
    result: dict[str, Path] = {}
    for f in sorted(SOURCES_DIR.glob("*Adapter.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        except ImportError as exc:
            raise ToolError(f"cannot import adapter {f.name}: {exc}") from exc
        key = getattr(mod, "SOURCE_KEY", None)
        if key:
            result[key] = f
    return result


def _scan_source_keys() -> tuple[str, ...]:
    """Use this function to read each adapter's SOURCE_KEY without importing provider libraries.

    Returns
    -------
    tuple[str, ...]
        Sorted SOURCE_KEY strings declared at module level in ``*Adapter.py``.
    """
    keys = set()
    for path in SOURCES_DIR.glob("*Adapter.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "SOURCE_KEY"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                keys.add(node.value.value)
    return tuple(sorted(keys))


# The schema lists valid sources; the server reads them once at startup.
_SOURCE_KEYS = _scan_source_keys()
SourceKey = Literal[_SOURCE_KEYS] if _SOURCE_KEYS else str  # type: ignore[valid-type]
SOURCE_ARG = Annotated[
    SourceKey,
    Field(description="Adapter key; list_adapters returns each one with its filters."),
]


def _resolve_adapter(source: str):
    """Use this function to load and instantiate the SourceAdapter subclass for a given source key.

    Parameters
    ----------
    source : str
        The SOURCE_KEY identifying the adapter (e.g. ``"hf_hub"``, ``"ultralytics"``).

    Returns
    -------
    SourceAdapter
        An instantiated adapter whose ``inspect()`` and ``fetch()`` methods are ready to call.

    Raises
    ------
    ToolError
        If no adapter file declares ``SOURCE_KEY = source``, or the adapter
        contains no ``SourceAdapter`` subclass.
    """
    from sightkit_learn.models.sources.SourceAdapter import SourceAdapter

    adapters = _load_adapters()
    if source not in adapters:
        raise ToolError(f"no adapter for {source!r}; available: {sorted(adapters)}")

    path = adapters[source]
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]

    for name in dir(mod):
        obj = getattr(mod, name)
        if (
            isinstance(obj, type)
            and issubclass(obj, SourceAdapter)
            and obj is not SourceAdapter
        ):
            return obj()
    raise ToolError(f"no SourceAdapter subclass found in {path}")


def _matches(field, value: str) -> bool:
    """Use this function to match a filter against a candidate field that may hold a list."""
    return value in field if isinstance(field, list) else field == value


def _register_call(decorator: ast.expr) -> tuple[str, list[str] | None] | None:
    """Use this function to read the name and cv_task from an ``@register("name", task=...)`` decorator node.

    Returns
    -------
    tuple[str, list[str] | None] or None
        The registered name and its task values (None when ``task`` is not a
        literal string or list of strings), or None when the node is not a
        ``register`` call with a literal name.
    """
    if not (isinstance(decorator, ast.Call) and decorator.args):
        return None
    func = decorator.func
    called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    first = decorator.args[0]
    if not (
        called == "register"
        and isinstance(first, ast.Constant)
        and isinstance(first.value, str)
    ):
        return None
    task = decorator.args[1] if len(decorator.args) > 1 else None
    task = next(
        (keyword.value for keyword in decorator.keywords if keyword.arg == "task"),
        task,
    )
    if task is None:
        return first.value, []
    items = task.elts if isinstance(task, (ast.List, ast.Tuple)) else [task]
    values = []
    for item in items:
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            values.append(item.value)
        elif (
            isinstance(item, ast.Attribute)
            and isinstance(item.value, ast.Name)
            and item.value.id == "CVTask"
            and item.attr in CVTask.__members__
        ):
            values.append(CVTask[item.attr].value)
        else:
            return first.value, None
    return first.value, values


def _local_models() -> dict[str, dict]:
    """Use this function to find in-repository nn.Module models marked with ``@register`` without importing them.

    Returns
    -------
    dict[str, dict]
        Registered name to its dotted ``location``, source ``file``, class
        ``documentation``, constructor ``declaration``, whether it defines
        ``from_config``, and the Hydra model configs that already point at it.
    """
    import yaml

    src = PROJECT_ROOT / "src"
    models: dict[str, dict] = {}
    for path in sorted(src.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        module = ".".join(path.relative_to(src).with_suffix("").parts)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            calls = [_register_call(item) for item in node.decorator_list]
            call = next((item for item in calls if item), None)
            if call is None:
                continue
            name, tasks = call
            methods = {
                item.name: item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            init = methods.get("__init__")
            models[name] = {
                "location": f"{module}.{node.name}",
                "file": path.relative_to(PROJECT_ROOT).as_posix(),
                "documentation": ast.get_docstring(node),
                "declaration": f"({ast.unparse(init.args)})" if init else None,
                "from_config": "from_config" in methods,
                "cv_task": tasks,
                "hydra_configs": [],
            }
    locations = {entry["location"]: entry for entry in models.values()}
    for config in sorted((PROJECT_ROOT / "feral-vision/conf/model").glob("*.yaml")):
        try:
            data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        architecture = data.get("architecture") if isinstance(data, dict) else None
        location = (
            architecture.get("location") if isinstance(architecture, dict) else None
        )
        if location in locations:
            locations[location]["hydra_configs"].append(
                config.relative_to(PROJECT_ROOT).as_posix()
            )
    return models


def _local_details(config: dict) -> dict:
    """Use this function to read architecture facts by building a repository model on the meta device.

    This imports the model's module and runs its constructor (no weight data),
    exactly as training's local builder would. Returns ``{"error": ...}`` when
    the build fails, such as a constructor that needs arguments.
    """
    from omegaconf import OmegaConf
    from sightkit_learn.models.architecture import meta_build, module_details
    from sightkit_learn.models.register_model import _build_local

    try:
        model = meta_build(lambda: _build_local(OmegaConf.create(config)))
        details = module_details(model)
    except Exception as exc:  # noqa: BLE001 - report any constructor failure to the caller
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {**details, "read_from": ["meta build"]}


# Where each kind of model states its input requirements.
_REQUIREMENT_DOCS = {
    "torch_hub": "the PyTorch or TorchVision docs of the model's builder and weights",
    "hf_hub": "the model card and the Transformers or timm docs of its model type",
    "ultralytics": "the Ultralytics docs of the model and its imgsz setting",
    "local": "the docstring and code of the class",
}


def _incomplete_requirements(source: str, details: dict) -> list[str]:
    """Use this function to name every unknown input requirement and the docs that state it for this kind of model.

    A record that lacks a requirement, such as YOLO's multiple of 32, is
    incomplete. That is not an error, and the facts that were found stay valid.
    """
    requirements = (
        "in_channels",
        "input_size",
        "min_input_size",
        "size_divisor",
        "fixed_input_size",
    )
    unknown = [name for name in requirements if details.get(name) is None]
    if not unknown:
        return []
    docs = _REQUIREMENT_DOCS.get(source, "the model's official docs")
    return [
        f"details is incomplete, not an error. Unknown: {', '.join(unknown)}. Read "
        f"{docs} before anything else, then search the web for how to find them. "
        "Never find a value by trying"
    ]


def _close_names(name: str, saved: list[str], limit: int = 5) -> list[str]:
    """Use this function to rank saved registry names that nearly match a requested name.

    Parameters
    ----------
    name : str
        Requested name that is not in the registry.
    saved : list[str]
        Names saved in the registry.
    limit : int
        Most suggestions to return.

    Returns
    -------
    list[str]
        Case-insensitive matches first, then names containing or contained in the
        request, then spelling matches, best first.
    """
    wanted = name.casefold()
    folded = {entry: entry.casefold() for entry in saved}
    same_case = [entry for entry, key in folded.items() if key == wanted]
    partial = [
        entry
        for entry, key in folded.items()
        if entry not in same_case and wanted and (wanted in key or key in wanted)
    ]
    spelling = difflib.get_close_matches(
        wanted, list(folded.values()), n=limit, cutoff=0.6
    )
    by_key = {key: entry for entry, key in folded.items()}
    ranked = same_case + partial + [by_key[key] for key in spelling]
    return list(dict.fromkeys(ranked))[:limit]


def _build_cfg(
    adapter,
    source: str,
    model_id: str,
    weights_id: list[str] | None,
    weights_location: str | None,
    architecture_location: str | None = None,
    architecture_kwargs: dict | None = None,
):
    """Use this function to construct an OmegaConf DictConfig in the shape expected by SourceAdapter.inspect().

    Parameters
    ----------
    adapter : SourceAdapter
        Adapter that chooses ``architecture.location`` when none is given.
    source : str
        Adapter source key written into ``architecture.source`` and, when weights
        are provided, ``weights.source``.
    model_id : str
        Hub repo ID or local model filename; written into ``architecture.id``.
    weights_id : list[str] or None
        Weight filenames or hub asset names. When ``None``, the ``weights`` key is
        omitted from the config entirely.
    weights_location : str or None
        Local directory for caching downloaded weights; ``None`` means the hub loads
        directly into memory.

    Returns
    -------
    omegaconf.DictConfig
        A struct with ``architecture`` (and optionally ``weights``) keys matching
        ``SourceConfig`` / ``WeightsConfig`` from ``config/schema.py``.
    """
    from omegaconf import OmegaConf

    location = architecture_location or adapter.default_location(model_id)
    if not location:
        raise ToolError(
            f"{source} requires architecture_location, such as the hubconf.py entrypoint resnet18"
        )
    d: dict = {
        "architecture": {
            "source": source,
            "id": model_id,
            "location": location,
            "location_type": adapter.location_type,
            "kwargs": architecture_kwargs or {},
        },
        "weights": None,
    }
    if weights_id:
        d["weights"] = {
            "source": source,
            "id": weights_id,
            "location": weights_location,
        }
    return OmegaConf.create(d)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def list_models(
    source: SOURCE_ARG,
    query: Annotated[
        str | None, Field(description="Text to search for in model names.")
    ] = None,
    repository: Annotated[
        str | None,
        Field(
            description="torch_hub: required owner/repo[:ref]. hf_hub: optional author. "
            "ultralytics: not accepted."
        ),
    ] = None,
    filters: Annotated[
        dict[str, str] | None,
        Field(
            description="Exact-match fields. list_adapters returns each source's "
            "filter names and, under filter_values, the valid values for fixed ones."
        ),
    ] = None,
    limit: Annotated[int, Field(ge=1, le=1000, description="Page size.")] = 100,
    offset: Annotated[
        int, Field(ge=0, description="Zero-based offset; pass next_offset for more.")
    ] = 0,
) -> str:
    """Use this function to discover models from a registered provider before inspecting them.

    Parameters
    ----------
    source : str
        Registered adapter key: hf_hub, torch_hub, or ultralytics.
    query : str, optional
        Model name search. Ultralytics searches its installed catalogue.
    repository : str, optional
        Required Torch Hub owner/repo[:ref], or Hugging Face author filter.
    filters : dict[str, str], optional
        Exact-match fields reported by list_adapters. All providers support
        model_id, architecture_location and cv_task (a project task, matched
        against each candidate's cv_task list); Ultralytics adds kind
        (architecture or checkpoint). list_adapters reports the valid values of
        fixed filters, and others are rejected. Filtering precedes
        pagination.
    limit, offset : int
        Page size (1–1000) and zero-based offset. Follow next_offset for more.

    Returns
    -------
    str
        JSON models with model_id and architecture_location for inspect_model,
        plus next_offset when another page is available.
    """
    adapter = _resolve_adapter(source)
    filters = filters or {}
    unsupported = filters.keys() - adapter.discovery_filters
    if unsupported:
        raise ToolError(
            f"unsupported {source} filters: {sorted(unsupported)}; supported: {sorted(adapter.discovery_filters)}"
        )
    for key, value in filters.items():
        allowed = adapter.filter_values.get(key)
        if allowed is not None and value not in allowed:
            raise ToolError(
                f"invalid {source} {key} {value!r}; valid: {', '.join(allowed)}"
            )
    try:
        candidates = adapter.list_models(
            query=query,
            repository=repository,
            cv_task=filters.get("cv_task"),
        )
        candidates = (
            row
            for row in candidates
            if all(_matches(row.get(key), value) for key, value in filters.items())
        )
        rows = list(islice(candidates, offset, offset + limit + 1))
    except Exception as exc:
        raise ToolError(f"could not list {source} models: {exc}") from exc
    return json.dumps(
        {
            "source": source,
            "models": rows[:limit],
            "next_offset": offset + limit if len(rows) > limit else None,
        },
        indent=2,
    )


@mcp.tool()
def inspect_model(
    source: SOURCE_ARG,
    model_id: Annotated[
        str,
        Field(
            description="Provider model ID. hf_hub: owner/name, such as facebook/detr-resnet-50. "
            "torch_hub: owner/repo[:ref], such as pytorch/vision:v0.20.1. "
            "ultralytics: checkpoint or architecture file, such as yolo11n.pt or "
            "cfg/models/rt-detr/rtdetr-l.yaml. list_models returns valid IDs."
        ),
    ],
    weights_id: Annotated[
        list[str] | None,
        Field(
            description="Weight filenames or hub asset names to record; "
            "inspect_model reports available ones under metadata."
        ),
    ] = None,
    weights_location: Annotated[
        str | None,
        Field(description="Local directory for downloaded weights."),
    ] = None,
    architecture_location: Annotated[
        str | None,
        Field(
            description="torch_hub: required hubconf.py entrypoint, such as resnet18. "
            "ultralytics: constructor, such as ultralytics.RTDETR; list_adapters "
            "lists the valid ones, and the default comes from the filename. "
            "hf_hub: defaults to the model's Hub page. Copy it from list_models."
        ),
    ] = None,
    architecture_kwargs: Annotated[
        dict | None,
        Field(
            description="Provider constructor options to record, such as Torch Hub "
            "weights=None; inspect_model returns the constructor documentation."
        ),
    ] = None,
) -> str:
    """Use this function to inspect a model via its source adapter and return metadata as JSON.

    Inspect provider information, then pass the result to ``save_model`` to
    retain it offline. Inspection does not contact MLflow or save a registry entry.
    Available provider weights are metadata; weights_id and constructor kwargs
    describe explicit setup choices, not automatically selected alternatives.

    Parameters
    ----------
    source : str
        Adapter source key (e.g. ``"hf_hub"``, ``"ultralytics"``, ``"torch_hub"``).
    model_id : str
        Hugging Face ``owner/name``, Torch Hub ``owner/repo[:ref]``, or an
        Ultralytics checkpoint or architecture file (e.g. ``"yolo11n.pt"``).
    weights_id : list[str], optional
        Weight filenames or hub asset names.
    weights_location : str, optional
        Local directory for caching downloaded weights.
    architecture_location : str, optional
        Required Torch Hub entrypoint (for example ``resnet18``). For
        Ultralytics, the constructor; defaults to the one the filename names.
    architecture_kwargs : dict, optional
        Provider constructor options, such as Torch Hub ``weights=None``.

    Returns
    -------
    str
        JSON containing ``config``, ``cv_task``, ``metadata`` and ``missing``.
        An empty outputs list is unknown, not an assertion of task support.
        ``missing`` names every input requirement that is still unknown, such as
        ``size_divisor``. The record is then incomplete, which is not an error.
        Read the docs that it names before anything else. Never find a value by
        trying.
    """
    adapter = _resolve_adapter(source)
    cfg = _build_cfg(
        adapter,
        source,
        model_id,
        weights_id,
        weights_location,
        architecture_location,
        architecture_kwargs,
    )
    from omegaconf import OmegaConf

    try:
        props, metadata = adapter.inspect(cfg)
    except Exception as exc:
        raise ToolError(
            f"could not inspect {source} model {model_id!r}: {exc}"
        ) from exc
    config = OmegaConf.to_container(cfg, resolve=True)
    details = metadata.pop("details", None)
    missing = (
        []
        if props.cv_task
        else [
            "cv_task: task is unknown or has no CVTask mapping; see provider metadata"
        ]
    )
    if details:
        config["details"] = details
    else:
        missing.append(f"details: {source} gave no architecture facts for this model")
    missing.extend(_incomplete_requirements(source, details or {}))
    return json.dumps(
        {
            "config": config,
            "cv_task": [t.value for t in props.cv_task],
            "metadata": metadata,
            "missing": missing,
        },
        indent=2,
    )


@mcp.tool()
def save_model(
    name: Annotated[
        str,
        Field(
            pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
            description="Local registry name and model config name, including a "
            "variant when applicable, such as yolo11n-seg. Letters, digits, '_', "
            "'.' and '-'.",
        ),
    ],
    config: Annotated[dict, Field(description="config returned by inspect_model.")],
    cv_task: Annotated[
        list[CVTask],
        Field(description="cv_task returned by inspect_model or get_model."),
    ],
    metadata: Annotated[dict, Field(description="metadata returned by inspect_model.")],
    overwrite: Annotated[
        bool,
        Field(description="Replace an existing registry entry and model config."),
    ] = False,
) -> str:
    """Use this function to save an inspected model in the registry and as a Hydra model config.

    Writes ``models/registry/model_registry.json`` and
    ``feral-vision/conf/model/<name>.yaml``, which training selects with
    ``model=<name>``. The config keeps ``details`` (architecture facts) and
    ``location_type``; ``cv_task`` and provider metadata stay in the registry.

    Parameters
    ----------
    name : str
        Local registry and config name, including a variant when applicable.
    config, metadata : dict
        Configuration and provider metadata returned by inspect_model.
    cv_task : list[str]
        Established CVTask values returned by inspection.
    overwrite : bool
        Explicitly replace an existing entry and config. Defaults to False.
    """
    from sightkit_learn.models.offline_registry import (
        save_model_definition,
        write_model_config,
    )
    from omegaconf.errors import OmegaConfBaseException

    conf_dir = PROJECT_ROOT / "feral-vision/conf/model"
    if (conf_dir / f"{name}.yaml").exists() and not overwrite:
        raise ToolError(
            f"could not save model {name!r}: feral-vision/conf/model/{name}.yaml "
            "already exists; set overwrite=True to replace it"
        )
    try:
        entry = save_model_definition(
            PROJECT_ROOT / "models/registry/model_registry.json",
            name,
            {
                "config": config,
                "cv_task": [CVTask(task).value for task in cv_task],
                "metadata": metadata,
            },
            overwrite=overwrite,
        )
        path = write_model_config(conf_dir, name, entry["config"], overwrite=True)
    except (ValueError, TypeError, OSError, OmegaConfBaseException) as exc:
        raise ToolError(f"could not save model {name!r}: {exc}") from exc
    return json.dumps(
        {
            "name": name,
            "config_file": path.relative_to(PROJECT_ROOT).as_posix(),
            **entry,
        },
        indent=2,
    )


@mcp.tool()
def get_model(
    name: Annotated[
        str,
        Field(
            description="Exact saved registry name, or the @register name of an "
            "in-repository nn.Module model. An unknown name returns the closest "
            "names to confirm; call again with the exact one."
        ),
    ],
) -> str:
    """Use this function to retrieve offline model information and Hydra YAML without provider access.

    Saved registry entries come first. Otherwise ``name`` may be the
    ``@register`` name of an nn.Module model defined in the repository's ``src``
    code, which is read without importing it.

    Parameters
    ----------
    name : str
        Name saved in the prep registry or registered in repository code. Only
        an exact name returns data; a near miss returns the closest names so the
        intended model can be confirmed before calling again with its exact name.

    Returns
    -------
    str
        JSON with ``name``, ``origin`` (``registry`` or ``local``), ``config``,
        ``cv_task``, ``metadata`` and ``yaml``. A local model's ``cv_task``
        comes from the ``task`` argument of its ``@register`` decorator.
    """
    from omegaconf import OmegaConf
    from sightkit_learn.models.offline_registry import (
        load_model_definition,
        model_definition,
    )

    registry = PROJECT_ROOT / "models/registry/model_registry.json"
    try:
        saved = (
            sorted(json.loads(registry.read_text(encoding="utf-8")))
            if registry.exists()
            else []
        )
    except (ValueError, OSError) as exc:
        raise ToolError(f"could not read the model registry: {exc}") from exc
    if name in saved:
        try:
            cfg, props, metadata = load_model_definition(registry, name)
        except (KeyError, ValueError, OSError) as exc:
            raise ToolError(f"could not read model {name!r}: {exc}") from exc
        return json.dumps(
            {
                "name": name,
                "origin": "registry",
                "config": OmegaConf.to_container(cfg, resolve=True),
                "cv_task": [task.value for task in props.cv_task],
                "metadata": metadata,
                "yaml": OmegaConf.to_yaml(cfg),
            },
            indent=2,
        )
    local = _local_models()
    if name in local:
        metadata = dict(local[name])
        tasks = metadata.pop("cv_task")
        valid = [member.value for member in CVTask]
        if tasks is None:
            raise ToolError(
                f"model {name!r} has a @register task that is not a literal string, "
                "CVTask member or list of them; valid cv_task values: "
                + ", ".join(valid)
            )
        invalid = [task for task in tasks if task not in valid]
        if invalid:
            raise ToolError(
                f"model {name!r} declares invalid task {invalid}; valid cv_task "
                "values: " + ", ".join(valid)
            )
        config = {
            "architecture": {
                "source": "local",
                "id": name,
                "location": metadata["location"],
                "location_type": "import_path",
                "kwargs": {},
            },
            "weights": None,
        }
        missing = (
            []
            if tasks
            else ["cv_task: add task=... to the model's @register decorator"]
        )
        details = _local_details(config)
        if "error" in details:
            missing.append(f"details: meta build failed: {details.pop('error')}")
        else:
            config["details"] = details
        missing.extend(_incomplete_requirements("local", details))
        try:
            entry = model_definition(config, tasks, metadata)
        except (ValueError, TypeError) as exc:
            raise ToolError(f"could not describe model {name!r}: {exc}") from exc
        return json.dumps(
            {
                "name": name,
                "origin": "local",
                "config": entry["config"],
                "cv_task": entry["cv_task"],
                "metadata": metadata,
                "yaml": OmegaConf.to_yaml(OmegaConf.create(entry["config"])),
                "missing": missing,
            },
            indent=2,
        )
    known = sorted({*saved, *local})
    close = _close_names(name, known)
    if close:
        raise ToolError(
            f"no model named {name!r}. Closest names: {', '.join(close)}. "
            "Confirm which one is meant, then call get_model with that exact name."
        )
    shown = ", ".join(known[:50]) or "none"
    more = f" and {len(known) - 50} more" if len(known) > 50 else ""
    raise ToolError(f"no model named {name!r} and no close match; known: {shown}{more}")


@mcp.tool()
def list_adapters() -> str:
    """Use this function to list all source adapters currently registered in sources/.

    Returns
    -------
    str
        JSON array of provider keys, their accepted discovery filters and,
        under ``filter_values``, the valid values of fixed filters.
    """
    adapters = _load_adapters()
    rows = [
        {
            "source_key": key,
            "filters": sorted(adapter.discovery_filters),
            "filter_values": {
                field: list(values) for field, values in adapter.filter_values.items()
            },
        }
        for key in sorted(adapters)
        for adapter in [_resolve_adapter(key)]
    ]
    return json.dumps(rows, indent=2)


if __name__ == "__main__":
    mcp.run()
