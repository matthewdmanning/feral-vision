"""Verify the model inspector starts and serves adapter tools over MCP 2 stdio."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import shutil
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from mcp.client.stdio import stdio_client

from mcp import ClientSession, StdioServerParameters
from sightkit_learn.models.ModelProperties import ModelProperties
from sightkit_learn.models.sources.HFAdapter import HFAdapter
from sightkit_learn.tasks import CVTask

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Stdio tool contract
# ---------------------------------------------------------------------------


async def _exercise_prep(project_root: Path) -> None:
    """Use this function to exercise real adapters, registry files and Hydra through MCP stdio."""
    from omegaconf import DictConfig, OmegaConf
    from sightkit_learn.models.offline_registry import load_model_definition

    repo = Path(__file__).resolve().parents[1]
    shutil.copytree(
        repo / "src/sightkit_learn/models/sources",
        project_root / "src/sightkit_learn/models/sources",
    )
    custom = project_root / "src/tinymodels/tiny.py"
    custom.parent.mkdir(parents=True)
    custom.write_text(
        '''from torch import nn
from sightkit_learn.models.register_model import register


@register("tiny-net", task=["detection"])
class TinyNet(nn.Module):
    """Two-layer test classifier."""

    def __init__(self, width: int = 4) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.LazyLinear(width))


class Helper(nn.Module):
    """Unregistered layer that is not a model."""
''',
        encoding="utf-8",
    )
    (project_root / "feral-vision/conf/model").mkdir(parents=True)
    (project_root / "feral-vision/conf/model/tiny.yaml").write_text(
        "architecture:\n  source: local\n  id: tiny-net\n"
        "  location: tinymodels.tiny.TinyNet\n",
        encoding="utf-8",
    )
    source_contents = {
        path: path.read_bytes()
        for path in (project_root / "src/sightkit_learn/models/sources").glob("*.py")
    }
    bootstrap = project_root / "provider_boundaries.py"
    bootstrap.write_text(
        r"""from unittest.mock import create_autospec
import runpy, sys
import torch
import ultralytics
import huggingface_hub
from torch import nn
from sightkit_learn.models import register_model
register_model.load_model_registry = create_autospec(register_model.load_model_registry, side_effect=AssertionError("MLflow is outside prep"))
huggingface_hub.model_info = create_autospec(huggingface_hub.model_info, return_value=huggingface_hub.ModelInfo(id="test/classifier", pipeline_tag="image-classification", config={"num_labels": 2, "id2label": {"0": "cat", "1": "dog"}}, siblings=[{"rfilename": "model.safetensors"}]))
huggingface_hub.HfApi.list_models = create_autospec(huggingface_hub.HfApi.list_models, side_effect=lambda *args, **kwargs: iter([huggingface_hub.ModelInfo(id="test/classifier", pipeline_tag="image-classification")]))
import base64, io, json, urllib.request
hub_source = "from torchvision.models import resnet18\nraise AssertionError(\"repository code must not execute\")\n"
hub_document = {"content": base64.b64encode(hub_source.encode()).decode(), "html_url": "https://github.com/pytorch/vision/blob/v0.20.1/hubconf.py"}
urllib.request.urlopen = create_autospec(urllib.request.urlopen, side_effect=lambda *args, **kwargs: io.BytesIO(json.dumps(hub_document).encode()))
for operation in ("load", "help", "list"):
    setattr(torch.hub, operation, create_autospec(getattr(torch.hub, operation), side_effect=AssertionError("prep must not execute provider code")))
ultralytics.YOLO = create_autospec(ultralytics.YOLO, side_effect=AssertionError("prep must not construct a model"))
server = runpy.run_path(sys.argv[1])
server["mcp"].run()
""",
        encoding="utf-8",
    )
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(bootstrap), str(repo / "mcp/server/main.py")],
        env={**os.environ, "PROJECT_ROOT": str(project_root)},
    )
    async with (
        stdio_client(parameters) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        providers = json.loads(
            (await session.call_tool("list_adapters", {})).content[0].text
        )
        assert {provider["source_key"] for provider in providers} == {
            "hf_hub",
            "torch_hub",
            "ultralytics",
        }
        tools = await session.list_tools()
        assert {tool.name for tool in tools.tools} == {
            "list_adapters",
            "list_models",
            "inspect_model",
            "save_model",
            "get_model",
        }
        for provider in providers:
            assert "model_id" in provider["filters"]
            assert provider["filter_values"].keys() <= set(provider["filters"])
        schemas = {tool.name: tool.input_schema for tool in tools.tools}
        for name in ("list_models", "inspect_model"):
            assert set(schemas[name]["properties"]["source"]["enum"]) == {
                provider["source_key"] for provider in providers
            }
        limit = schemas["list_models"]["properties"]["limit"]
        assert (limit["minimum"], limit["maximum"]) == (1, 1000)
        outputs = schemas["save_model"]["properties"]["cv_task"]["items"]
        task_enum = schemas["save_model"]["$defs"][outputs["$ref"].rsplit("/", 1)[1]]
        assert set(task_enum["enum"]) == {
            "seg_instance",
            "seg_semantic",
            "detection",
            "classification",
            "pose",
        }
        rejected = await session.call_tool(
            "save_model",
            {"name": "bad", "config": {}, "cv_task": ["detect"], "metadata": {}},
        )
        assert rejected.is_error
        assert "detection" in rejected.content[0].text
        for source, model_id, location, expected_task in [
            ("hf_hub", "test/classifier", None, "classification"),
            ("torch_hub", "pytorch/vision:v0.20.1", "resnet18", "classification"),
            ("ultralytics", "yolo11n.pt", None, "detection"),
        ]:
            discovered = await session.call_tool(
                "list_models",
                {
                    "source": source,
                    "query": "yolo11n.pt" if source == "ultralytics" else None,
                    "repository": model_id if source == "torch_hub" else None,
                    "limit": 1,
                },
            )
            assert not discovered.is_error, discovered.content
            candidates = json.loads(discovered.content[0].text)["models"]
            assert len(candidates) == 1
            assert candidates[0]["model_id"] == model_id
            arguments = {
                "source": source,
                "model_id": candidates[0]["model_id"],
                "architecture_location": candidates[0]["architecture_location"],
            }
            inspected = await session.call_tool("inspect_model", arguments)
            assert not inspected.is_error, inspected.content
            entry = json.loads(inspected.content[0].text)
            [incomplete] = entry.pop("missing")
            unknown = {
                "hf_hub": "in_channels, input_size, min_input_size, size_divisor, "
                "fixed_input_size",
                "torch_hub": "size_divisor, fixed_input_size",
                "ultralytics": "min_input_size, fixed_input_size",
            }[source]
            assert f"Unknown: {unknown}." in incomplete
            assert entry["cv_task"] == [expected_task]
            assert entry["metadata"]
            assert entry["config"]["weights"] is None
            name = source + "-example"
            assert (
                entry["config"]["architecture"]["location_type"]
                == {
                    "hf_hub": "url",
                    "torch_hub": "hub_entrypoint",
                    "ultralytics": "import_path",
                }[source]
            )
            assert entry["config"]["details"]["read_from"]
            saved = await session.call_tool("save_model", {"name": name, **entry})
            assert not saved.is_error, saved.content
            config_file = json.loads(saved.content[0].text)["config_file"]
            assert config_file == f"feral-vision/conf/model/{name}.yaml"
            stored = OmegaConf.load(project_root / config_file)
            assert list(stored["defaults"]) == ["model_schema", "_self_"]
            stored_details = OmegaConf.to_container(stored.details)
            assert entry["config"]["details"].items() <= stored_details.items()
            again = await session.call_tool("save_model", {"name": name, **entry})
            assert again.is_error
            assert "overwrite=True" in again.content[0].text
            retrieved = await session.call_tool("get_model", {"name": name})
            assert not retrieved.is_error, retrieved.content
            result = json.loads(retrieved.content[0].text)
            assert result["metadata"] == entry["metadata"]
            assert (
                OmegaConf.to_container(OmegaConf.create(result["yaml"]))
                == result["config"]
            )
            cfg, props, metadata = load_model_definition(
                project_root / "models/registry/model_registry.json", name
            )
            assert isinstance(cfg, DictConfig)
            assert cfg.architecture.source == source
            assert [task.value for task in props.cv_task] == [expected_task]
            assert metadata == entry["metadata"]
        page = await session.call_tool(
            "list_models", {"source": "ultralytics", "query": "yolo11", "limit": 1}
        )
        first = json.loads(page.content[0].text)
        assert first["next_offset"] == 1
        page = await session.call_tool(
            "list_models",
            {
                "source": "ultralytics",
                "query": "yolo11",
                "limit": 1,
                "offset": first["next_offset"],
            },
        )
        second = json.loads(page.content[0].text)
        assert first["models"] != second["models"]
        no_repository = await session.call_tool("list_models", {"source": "torch_hub"})
        assert no_repository.is_error
        assert "requires repository" in no_repository.content[0].text
        unsupported = await session.call_tool(
            "list_models",
            {
                "source": "ultralytics",
                "filters": {"pipeline_tag": "image-classification"},
            },
        )
        assert unsupported.is_error
        assert "unsupported ultralytics filters" in unsupported.content[0].text
        for source, filters, repository in [
            ("hf_hub", {"cv_task": "classification"}, None),
            ("ultralytics", {"cv_task": "pose"}, None),
            (
                "torch_hub",
                {"cv_task": "classification"},
                "pytorch/vision:v0.20.1",
            ),
            (
                "torch_hub",
                {"architecture_location": "resnet18"},
                "pytorch/vision:v0.20.1",
            ),
            ("ultralytics", {"kind": "checkpoint"}, None),
        ]:
            result = await session.call_tool(
                "list_models",
                {
                    "source": source,
                    "filters": filters,
                    "repository": repository,
                    "query": "yolo11" if source == "ultralytics" else None,
                    "limit": 2,
                },
            )
            assert not result.is_error, result.content
            rows = json.loads(result.content[0].text)["models"]
            assert rows
            assert all(
                all(
                    value in row[key] if key == "cv_task" else row[key] == value
                    for key, value in filters.items()
                )
                for row in rows
            )
        for source, filters in [
            ("hf_hub", {"cv_task": "keypoints"}),
            ("ultralytics", {"kind": "weights"}),
        ]:
            invalid = await session.call_tool(
                "list_models", {"source": source, "filters": filters}
            )
            assert invalid.is_error
            allowed = next(
                provider["filter_values"]
                for provider in providers
                if provider["source_key"] == source
            )[next(iter(filters))]
            assert all(value in invalid.content[0].text for value in allowed)
        rtdetr = await session.call_tool(
            "inspect_model", {"source": "ultralytics", "model_id": "rtdetr-l.pt"}
        )
        assert not rtdetr.is_error, rtdetr.content
        rtdetr_entry = json.loads(rtdetr.content[0].text)
        assert (
            rtdetr_entry["config"]["architecture"]["location"] == "ultralytics.RTDETR"
        )
        assert rtdetr_entry["cv_task"] == ["detection"]
        unknown = await session.call_tool("get_model", {"name": "absent"})
        assert unknown.is_error
        assert "hf_hub-example" in unknown.content[0].text
        for near_miss, expected in [
            ("Ultralytics-Example", "ultralytics-example"),
            ("ultralytics", "ultralytics-example"),
            ("torch_hub-exmaple", "torch_hub-example"),
        ]:
            fuzzy = await session.call_tool("get_model", {"name": near_miss})
            assert fuzzy.is_error
            text = fuzzy.content[0].text
            assert f"Closest names: {expected}" in text
            assert "call get_model with that exact name" in text
        local = await session.call_tool("get_model", {"name": "tiny-net"})
        assert not local.is_error, local.content
        local_entry = json.loads(local.content[0].text)
        assert local_entry["origin"] == "local"
        assert local_entry["config"]["architecture"] == {
            "source": "local",
            "id": "tiny-net",
            "location": "tinymodels.tiny.TinyNet",
            "location_type": "import_path",
            "output_size": {},
            "num_classes": None,
            "kwargs": {},
        }
        assert local_entry["cv_task"] == ["detection"]
        [incomplete] = local_entry["missing"]
        assert "Read the docstring and code of the class" in incomplete
        assert local_entry["config"]["details"]["output_size"] == {"out_features": 4}
        assert local_entry["config"]["details"]["read_from"] == ["meta build"]
        assert local_entry["metadata"]["file"] == "src/tinymodels/tiny.py"
        assert local_entry["metadata"]["declaration"] == "(self, width: int=4)"
        assert local_entry["metadata"]["from_config"] is False
        assert local_entry["metadata"]["hydra_configs"] == [
            "feral-vision/conf/model/tiny.yaml"
        ]
        assert (
            OmegaConf.to_container(OmegaConf.create(local_entry["yaml"]))
            == local_entry["config"]
        )
        sys.path.insert(0, str(project_root / "src"))
        try:
            from sightkit_learn.models.register_model import _build_local

            built = _build_local(OmegaConf.create(local_entry["config"]))
        finally:
            sys.path.remove(str(project_root / "src"))
            sys.modules.pop("tinymodels.tiny", None)
            sys.modules.pop("tinymodels", None)
        assert type(built).__name__ == "TinyNet"
        helper = await session.call_tool("get_model", {"name": "Helper"})
        assert helper.is_error
        near_local = await session.call_tool("get_model", {"name": "tiny_net"})
        assert near_local.is_error
        assert "Closest names: tiny-net" in near_local.content[0].text
        refused = await session.call_tool(
            "inspect_model", {"source": "ultralytics", "model_id": "absent.pt"}
        )
        assert refused.is_error
        assert "no published architecture metadata" in refused.content[0].text
        path = project_root / "models/registry/model_registry.json"
        before = path.read_bytes()
        duplicate = await session.call_tool("save_model", {"name": name, **entry})
        assert duplicate.is_error
        assert "already exists" in duplicate.content[0].text
        assert path.read_bytes() == before
        invalid = await session.call_tool(
            "save_model",
            {"name": "invalid", **entry, "cv_task": ["unsupported_task"]},
        )
        assert invalid.is_error
        assert "unsupported_task" in invalid.content[0].text
        assert path.read_bytes() == before
        unmapped = await session.call_tool(
            "save_model",
            {
                "name": "provider-task",
                **entry,
                "cv_task": [],
                "metadata": {"task": "depth"},
            },
        )
        assert not unmapped.is_error, unmapped.content
        recovered = await session.call_tool("get_model", {"name": "provider-task"})
        assert not recovered.is_error, recovered.content
        recovered_entry = json.loads(recovered.content[0].text)
        assert recovered_entry["cv_task"] == []
        assert recovered_entry["metadata"] == {"task": "depth"}
        assert all(
            path.read_bytes() == content for path, content in source_contents.items()
        )


@pytest.mark.as_needed
def test_model_inspector_gathers_and_saves_all_providers_offline(
    tmp_path: Path,
) -> None:
    """Use this function to verify prep ends with provider metadata and usable Hydra config."""
    asyncio.run(asyncio.wait_for(_exercise_prep(tmp_path), timeout=60))


_REQUIREMENTS = {
    "in_channels": 3,
    "input_size": [640, 640],
    "min_input_size": [32, 32],
    "size_divisor": 32,
    "fixed_input_size": False,
}


@pytest.mark.parametrize("unknown", list(_REQUIREMENTS))
def test_inspection_reports_unknown_requirements_as_incomplete(unknown, monkeypatch):
    """Verify an unknown size or channel count points to the docs of the model's type and does not fail."""
    path = Path(__file__).parents[1] / "mcp/server/main.py"
    spec = importlib.util.spec_from_file_location("model_inspector_server", path)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    details = {**_REQUIREMENTS, unknown: None}
    inspected = (
        ModelProperties(cv_task=[CVTask.CLASSIFICATION]),
        {"details": details},
    )
    monkeypatch.setattr(
        HFAdapter, "inspect", create_autospec(HFAdapter.inspect, return_value=inspected)
    )
    monkeypatch.setattr(server, "_resolve_adapter", lambda source: HFAdapter())

    result = json.loads(server.inspect_model("hf_hub", "test/model"))

    assert result["config"]["details"] == details  # what was found is kept
    [incomplete] = result["missing"]
    assert f"incomplete, not an error. Unknown: {unknown}." in incomplete
    assert "Read the model card" in incomplete


def test_offline_registry_preserves_saved_data_when_replacement_fails(
    tmp_path, monkeypatch
):
    """Use this function to verify a failed write cannot truncate gathered model information."""
    from sightkit_learn.models import offline_registry

    path = tmp_path / "model_registry.json"
    entry = {
        "config": {
            "architecture": {
                "source": "ultralytics",
                "id": "yolo11n.pt",
                "location": "ultralytics.YOLO",
            }
        },
        "cv_task": ["detection"],
        "metadata": {"nc": 80},
    }
    offline_registry.save_model_definition(path, "detector", entry)
    before = path.read_bytes()
    replace = create_autospec(
        offline_registry.os.replace, side_effect=PermissionError("registry is locked")
    )
    monkeypatch.setattr(offline_registry.os, "replace", replace)
    with pytest.raises(PermissionError, match="registry is locked"):
        offline_registry.save_model_definition(path, "another-detector", entry)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_offline_registry_reads_existing_model_metadata(tmp_path: Path):
    """Use this function to keep existing prep entries readable without losing provider metadata."""
    from sightkit_learn.models.offline_registry import load_model_definition

    path = tmp_path / "model_registry.json"
    path.write_text(
        json.dumps(
            {
                "yolo11n-seg": {
                    "config": {
                        "architecture": {
                            "source": "ultralytics",
                            "id": "yolo11n-seg.pt",
                            "location": "ultralytics.YOLO",
                        }
                    },
                    "model_outputs": ["seg_instance"],
                    "nc": 2,
                    "names": {"0": "cat", "1": "dog"},
                }
            }
        ),
        encoding="utf-8",
    )
    cfg, props, metadata = load_model_definition(path, "yolo11n-seg")
    assert cfg.architecture.id == "yolo11n-seg.pt"
    assert [task.value for task in props.cv_task] == ["seg_instance"]
    assert metadata["nc"] == 2
    assert len(metadata["names"]) == metadata["nc"]
    assert "model_outputs" not in metadata


def test_register_rejects_unknown_tasks():
    """Use this function to verify a custom model's declared cv_task fails early when invalid."""
    from sightkit_learn.models.register_model import register

    from sightkit_learn.tasks import CVTask

    assert register("ok", task="classification")(object) is object
    assert register("ok", task=["detection", CVTask.POSE])(object) is object
    with pytest.raises(ValueError, match="valid cv_task values: seg_instance"):
        register("bad", task="detect")


def test_register_tasks_match_every_source(monkeypatch, tmp_path: Path):
    """Use this function to verify custom models and providers share one cv_task value set."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp/server"))
    try:
        import main as server
    finally:
        sys.path.pop(0)
    from sightkit_learn.models.sources.SourceAdapter import SourceAdapter
    from sightkit_learn.tasks import CVTask

    shared = [member.value for member in CVTask]
    assert list(SourceAdapter.filter_values["cv_task"]) == shared
    package = tmp_path / "src/custom"
    package.mkdir(parents=True)
    (package / "models.py").write_text(
        """from sightkit_learn.models.register_model import register
from sightkit_learn.tasks import CVTask


@register("by-member", task=[CVTask.SEG_SEMANTIC, "pose"])
class ByMember:
    pass


@register("bad-task", task="segmentation")
class BadTask:
    pass
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    entry = json.loads(server.get_model(name="by-member"))
    assert entry["cv_task"] == ["seg_semantic", "pose"]
    with pytest.raises(Exception, match="valid cv_task values: " + ", ".join(shared)):
        server.get_model(name="bad-task")
