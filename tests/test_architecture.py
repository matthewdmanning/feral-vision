"""Verify architecture facts come from meta-device builds and provider metadata, then persist as Hydra YAML."""

from __future__ import annotations

from pathlib import Path

import pytest
import torchvision
from omegaconf import OmegaConf
from torch import nn

from sightkit_learn.config.schema import ModelConfig
from sightkit_learn.models.architecture import meta_build, module_details
from sightkit_learn.models.default import Net
from sightkit_learn.models.offline_registry import write_model_config
from sightkit_learn.models.sources.HFAdapter import _config_details
from sightkit_learn.models.sources.TorchHubAdapter import _vision_details
from sightkit_learn.models.sources.UltralyticsAdapter import UltralyticsAdapter


def test_meta_build_reads_layers_without_weight_data():
    """Use this function to verify a meta build exposes layer sizes but holds no data."""
    model = meta_build(Net)
    assert all(parameter.is_meta for parameter in model.parameters())
    assert module_details(model) == {
        "num_params": 62006,
        "in_channels": 3,
        "output_size": {"out_features": 10},
    }


def test_lazy_layers_leave_unknown_sizes_out():
    """Use this function to verify lazy layers do not report sizes they have not learned."""
    model = meta_build(lambda: nn.Sequential(nn.Flatten(), nn.LazyLinear(4)))
    assert module_details(model) == {"output_size": {"out_features": 4}}


@pytest.mark.parametrize(
    "entrypoint,expected",
    [
        (
            "resnet18",
            {
                "in_channels": 3,
                "output_size": {"classes": 1000},
                "input_size": [224, 224],
            },
        ),
        (
            "keypointrcnn_resnet50_fpn",
            {"in_channels": 3, "output_size": {"classes": 2, "keypoints": 17}},
        ),
        (
            "deeplabv3_resnet50",
            {
                "in_channels": 3,
                "output_size": {"classes": 21},
                "input_size": [520, 520],
            },
        ),
    ],
)
def test_torchvision_details_combine_meta_build_and_weights(entrypoint, expected):
    """Use this function to verify TorchVision facts come from its installed builders and weight metadata."""
    builder = torchvision.models.get_model_builder(entrypoint)
    details = _vision_details(torchvision, entrypoint, builder)
    assert expected.items() <= details.items()
    assert details["num_params"] > 0
    assert details["read_from"] == ["meta build", "weights metadata"]
    assert "out_features" not in details["output_size"]


def test_hugging_face_details_use_config_and_installed_class():
    """Use this function to verify Hub config facts and a meta build of the installed Transformers class."""
    details = _config_details(
        {
            "model_type": "resnet",
            "architectures": ["ResNetForImageClassification"],
            "num_channels": 3,
            "id2label": {"0": "cat", "1": "dog"},
            "image_size": 224,
        }
    )
    assert details["in_channels"] == 3
    assert details["output_size"] == {"classes": 2}
    assert details["input_size"] == [224, 224]
    assert details["num_params"] > 0
    assert details["read_from"] == ["Hub config.json", "meta build"]
    unknown = _config_details({"architectures": ["NotInTransformers"], "num_labels": 4})
    assert unknown == {"output_size": {"classes": 4}, "read_from": ["Hub config.json"]}


def test_ultralytics_details_come_from_architecture_yaml():
    """Use this function to verify Ultralytics facts come from its YAML, including keypoints."""
    cfg = OmegaConf.create(
        {"architecture": {"id": "yolo11n-pose.pt", "location": "ultralytics.YOLO"}}
    )
    _, metadata = UltralyticsAdapter().inspect(cfg)
    assert metadata["details"] == {
        "in_channels": 3,
        "output_size": {"classes": 80, "keypoints": 17},
        "read_from": ["architecture YAML"],
    }


def test_model_config_yaml_round_trips_and_refuses_silent_overwrite(tmp_path: Path):
    """Use this function to verify saved model configs validate against ModelConfig and keep details."""
    config = {
        "architecture": {
            "source": "hf_hub",
            "id": "test/classifier",
            "location": "https://huggingface.co/test/classifier",
            "location_type": "url",
        },
        "details": {
            "in_channels": 3,
            "output_size": {"classes": 2},
            "read_from": ["Hub config.json"],
        },
    }
    path = write_model_config(tmp_path, "classifier", config)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[2:5] == ["defaults:", "  - model_schema", "  - _self_"]
    loaded = OmegaConf.load(path)
    del loaded["defaults"]
    merged = OmegaConf.merge(OmegaConf.structured(ModelConfig), loaded)
    assert merged.architecture.location_type.value == "url"
    assert merged.details.output_size == {"classes": 2}
    with pytest.raises(ValueError, match="overwrite=True"):
        write_model_config(tmp_path, "classifier", config)
    config["architecture"]["location_type"] = "bogus"
    with pytest.raises(Exception, match="import_path, url, hub_entrypoint"):
        write_model_config(tmp_path, "other", config)
