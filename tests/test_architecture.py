"""Verify architecture facts come from meta-device builds and provider metadata, then persist as Hydra YAML."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torchvision
from omegaconf import OmegaConf
from torch import nn
from transformers import AutoConfig

from sightkit_learn.config.schema import ArchitectureDetails, ModelConfig
from sightkit_learn.models.architecture import (
    check_image_size,
    meta_build,
    module_details,
)
from sightkit_learn.models.default import Net
from sightkit_learn.models.offline_registry import write_model_config
from sightkit_learn.models.sources.HFAdapter import (
    _FIXED_SIZE_MODEL_TYPES,
    HFAdapter,
    _config_details,
    _fixed_size_details,
)
from sightkit_learn.models.sources.TorchHubAdapter import _vision_details
from sightkit_learn.models.sources.UltralyticsAdapter import (
    UltralyticsAdapter,
    _size_details,
)


VISION_DOCS = (
    "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models"
)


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
    ("facts", "rule"),
    [
        ({"input_size": [32, 32], "fixed_input_size": True}, "fixed_input_size"),
        ({"min_input_size": [32, 65]}, "min_input_size"),
        ({"size_divisor": 32}, "size_divisor"),
    ],
)
@pytest.mark.parametrize("build", [dict, lambda facts: ArchitectureDetails(**facts)])
def test_image_size_check_names_the_broken_rule(facts, rule, build):
    """Use this function to verify each size rule, for inspector output and schema objects."""
    with pytest.raises(ValueError, match=rf"image size 48 .*{rule}"):
        check_image_size(build(facts), 48)


@pytest.mark.parametrize(
    "details",
    [
        None,
        ArchitectureDetails(),
        ArchitectureDetails(input_size=[32, 32], fixed_input_size=False),
        ArchitectureDetails(input_size=[32, 32]),
        ArchitectureDetails(fixed_input_size=True),
        ArchitectureDetails(
            input_size=[64, 64],
            min_input_size=[64, 64],
            size_divisor=32,
            fixed_input_size=True,
        ),
    ],
)
def test_image_size_check_ignores_unknown_facts(details):
    """Use this function to verify unknown facts never reject a size, nor does a valid one."""
    check_image_size(details, 64)


@pytest.mark.parametrize(
    ("entrypoint", "expected"),
    [
        (
            "resnet18",
            {
                "in_channels": 3,
                "output_size": {"classes": 1000},
                "input_size": [224, 224],
                "image_mean": [0.485, 0.456, 0.406],
                "image_std": [0.229, 0.224, 0.225],
                "read_from": ["weights metadata"],
            },
        ),
        (
            "keypointrcnn_resnet50_fpn",
            {
                "in_channels": 3,
                "output_size": {"classes": 2, "keypoints": 17},
                "size_divisor": 1,
                "fixed_input_size": False,
                "read_from": [
                    "weights metadata",
                    f"{VISION_DOCS}.detection.keypointrcnn_resnet50_fpn.html",
                ],
            },
        ),
        (
            "fasterrcnn_resnet50_fpn",
            {
                "in_channels": 3,
                "output_size": {"classes": 91},
                "input_size": [800, 800],
                "read_from": [
                    "weights metadata",
                    f"{VISION_DOCS}.detection.fasterrcnn_resnet50_fpn.html",
                ],
            },
        ),
        (
            "ssd300_vgg16",
            {
                "in_channels": 3,
                "output_size": {"classes": 91},
                "input_size": [300, 300],
                "read_from": [
                    "weights metadata",
                    f"{VISION_DOCS}.detection.ssd300_vgg16.html",
                ],
            },
        ),
        (
            "regnet_y_400mf",
            {
                "in_channels": 3,
                "output_size": {"classes": 1000},
                "input_size": [224, 224],
                "read_from": ["weights metadata"],
            },
        ),
        (
            "deeplabv3_resnet50",
            {
                "in_channels": 3,
                "output_size": {"classes": 21},
                "input_size": [520, 520],
                "read_from": ["weights metadata"],
            },
        ),
    ],
)
def test_torchvision_details_use_the_method_of_the_model_type(entrypoint, expected):
    """Use this function to verify TorchVision facts come from its weight metadata and docs."""
    details = _vision_details(torchvision, entrypoint)
    assert expected.items() <= details.items()
    assert details["num_params"] > 0
    assert "out_features" not in details["output_size"]


@pytest.mark.parametrize(
    ("entrypoint", "kwargs", "size"),
    [
        ("vit_b_16", None, 224),
        ("vit_b_16", {"image_size": 256}, 256),
        ("vit_h_14", None, 224),  # its weights need 518, but none are selected
        ("vit_h_14", {"weights": "DEFAULT"}, 518),
        ("vit_b_16", {"weights": "ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1"}, 384),
    ],
)
def test_torchvision_transformers_with_one_size_reject_others(entrypoint, kwargs, size):
    details = _vision_details(torchvision, entrypoint, kwargs)
    assert details["input_size"] == [size, size]
    check_image_size(details, size)
    with pytest.raises(ValueError, match="fixed_input_size"):
        check_image_size(details, size + 32)


@pytest.mark.parametrize(
    "entrypoint", ["resnet18", "swin_t", "fasterrcnn_resnet50_fpn"]
)
def test_torchvision_models_that_take_any_size_are_not_fixed(entrypoint):
    details = _vision_details(torchvision, entrypoint)
    assert not details.get("fixed_input_size")


def test_torchvision_detection_models_normalize_their_own_input():
    entrypoint = "fasterrcnn_resnet50_fpn"
    details = _vision_details(torchvision, entrypoint)
    assert "image_mean" not in details
    assert "image_std" not in details


@pytest.mark.parametrize(
    ("entrypoint", "kwargs", "size"),
    [
        ("keypointrcnn_resnet50_fpn", {}, None),  # trains at several sizes
        ("fasterrcnn_mobilenet_v3_large_320_fpn", {}, None),
        ("fasterrcnn_mobilenet_v3_large_320_fpn", {"min_size": 320}, [320, 320]),
        ("retinanet_resnet50_fpn_v2", {"min_size": 640}, [640, 640]),
        ("ssdlite320_mobilenet_v3_large", {}, [320, 320]),
    ],
)
def test_detection_size_is_recorded_only_when_the_docs_state_it(
    entrypoint, kwargs, size
):
    details = _vision_details(torchvision, entrypoint, kwargs)
    assert details.get("input_size") == size


@pytest.mark.parametrize("entrypoint", ["vit_b_16", "ssd300_vgg16", "resnet18"])
def test_torchvision_and_hugging_face_inspection_builds_no_model(entrypoint):
    # Every one of these models has a convolution; TorchVision's image presets do not.
    with mock.patch("torch.nn.Conv2d.__init__", autospec=True) as constructor:
        assert _vision_details(torchvision, entrypoint)
        assert _config_details(
            {"model_type": "vit", "architectures": ["ViTForImageClassification"]}
        )
    constructor.assert_not_called()


def test_hugging_face_details_use_hub_files_and_config_class_defaults():
    details = _config_details(
        {
            "model_type": "resnet",
            "architectures": ["ResNetForImageClassification"],
            "id2label": {"0": "cat", "1": "dog"},
            "image_size": 224,
        },
        num_params=25,
    )
    assert details == {
        "in_channels": 3,
        "output_size": {"classes": 2},
        "input_size": [224, 224],
        "num_params": 25,
        "read_from": [
            "Hub config.json",
            "Hub safetensors metadata",
            "Transformers config class",
        ],
    }
    unknown = _config_details({"model_type": "not_in_transformers", "num_labels": 4})
    assert unknown == {"output_size": {"classes": 4}, "read_from": ["Hub config.json"]}


@pytest.mark.parametrize("model_type", sorted(_FIXED_SIZE_MODEL_TYPES))
def test_fixed_size_transformers_types_state_their_only_size(model_type):
    """Use this function to verify each listed type against its installed config class."""
    config = AutoConfig.for_model(model_type)
    size = config.image_size
    size = [size, size] if isinstance(size, int) else list(size)
    facts = _fixed_size_details(config)
    assert facts == {"input_size": size, "fixed_input_size": True}


@pytest.mark.parametrize("model_type", ["beit", "dinov2", "siglip", "swin"])
def test_types_without_a_documented_fixed_size_get_no_fact(model_type):
    assert _fixed_size_details(AutoConfig.for_model(model_type)) == {}


def test_hugging_face_vit_config_rejects_other_sizes():
    details = _config_details(
        {
            "model_type": "vit",
            "architectures": ["ViTForImageClassification"],
            "image_size": 384,
        }
    )
    check_image_size(details, 384)
    with pytest.raises(ValueError, match="fixed_input_size"):
        check_image_size(details, 256)


@pytest.mark.parametrize(
    ("change", "stated"),
    [
        ({}, True),
        ({"do_normalize": True, "rescale_factor": 0.00392156862745098}, True),
        ({"do_normalize": False}, False),
        ({"do_rescale": False}, False),
        ({"rescale_factor": 1 / 127.5}, False),
        ({"rescale_offset": True}, False),
        ({"image_std": None}, False),
    ],
)
def test_hugging_face_normalization_is_for_pixels_from_0_to_1(change, stated):
    processor = {"image_mean": [0.5] * 3, "image_std": [0.25] * 3, **change}
    details = _config_details({"num_channels": 3, "image_size": 32}, processor)
    facts = {key: details[key] for key in ("image_mean", "image_std") if key in details}
    expected = {"image_mean": [0.5] * 3, "image_std": [0.25] * 3}
    assert facts == (expected if stated else {})
    assert ("Hub preprocessor_config.json" in details["read_from"]) is stated


@pytest.mark.parametrize("fixed", [True, False])
def test_timm_config_states_channels_size_and_whether_it_is_fixed(fixed):
    """Use this function to verify timm's documented (channels, height, width) input size."""
    details = _config_details(
        {
            "architecture": "vit_base_patch16_224",
            "num_classes": 1000,
            "pretrained_cfg": {
                "input_size": [3, 224, 288],
                "fixed_input_size": fixed,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.25, 0.25, 0.25],
            },
        }
    )
    assert details == {
        "in_channels": 3,
        "input_size": [224, 288],
        "fixed_input_size": fixed,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.25, 0.25, 0.25],
        "output_size": {"classes": 1000},
        "read_from": ["Hub config.json"],
    }


@pytest.mark.parametrize(
    ("processor", "expected"),
    [
        ({"crop_size": {"height": 24, "width": 32}, "size": 40}, [24, 32]),
        ({"crop_size": 24, "do_center_crop": False, "size": 40}, [40, 40]),
        ({"size": {"shortest_edge": 40}}, [40, 40]),
        ({"size": 40, "do_resize": False}, None),
        ({"size": {"shortest_edge": 40, "longest_edge": 80}}, None),
        ({"size": 40, "max_size": 80}, None),
    ],
)
def test_hugging_face_size_falls_back_to_the_preprocessor(
    processor, expected, tmp_path: Path
):
    """Use this function to verify which preprocessor sizes give one fixed model input."""
    for name, content in [
        ("config.json", {"num_channels": 3}),
        ("preprocessor_config.json", processor),
    ]:
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
    info = SimpleNamespace(
        pipeline_tag=None,
        sha="0" * 40,
        siblings=[SimpleNamespace(rfilename=path.name) for path in tmp_path.iterdir()],
        safetensors=None,
    )
    source = "sightkit_learn.models.sources.HFAdapter"
    with (
        mock.patch(f"{source}.model_info", autospec=True, return_value=info),
        mock.patch(
            f"{source}.hf_hub_download",
            autospec=True,
            side_effect=lambda repo_id, filename, revision: str(tmp_path / filename),
        ),
    ):
        _, metadata = HFAdapter().inspect(
            OmegaConf.create({"architecture": {"id": "test/model"}})
        )
    details = metadata["details"]
    assert details.get("input_size") == expected
    assert ("Hub preprocessor_config.json" in details["read_from"]) is (
        expected is not None
    )


def test_ultralytics_details_come_from_architecture_yaml():
    """Use this function to verify Ultralytics facts come from its YAML, without its placeholder nc or kpt_shape."""
    cfg = OmegaConf.create(
        {"architecture": {"id": "yolo11n-pose.pt", "location": "ultralytics.YOLO"}}
    )
    _, metadata = UltralyticsAdapter().inspect(cfg)
    assert metadata["details"] == {
        "in_channels": 3,
        "output_size": {},
        "input_size": [640, 640],
        "size_divisor": 32,
        "read_from": [
            "architecture YAML",
            "Ultralytics defaults",
            "https://docs.ultralytics.com/models/yolo11",
            "https://docs.ultralytics.com/tasks/pose",
            "https://docs.ultralytics.com/reference/utils/checks/",
        ],
    }


def test_ultralytics_obb_facts_use_the_size_of_the_published_weights():
    """Use this function to verify OBB records the 1024 pixels that its task docs state."""
    cfg = OmegaConf.create(
        {"architecture": {"id": "yolo11n-obb.pt", "location": "ultralytics.YOLO"}}
    )
    _, metadata = UltralyticsAdapter().inspect(cfg)
    assert metadata["details"] == {
        "in_channels": 3,
        "output_size": {},
        "input_size": [1024, 1024],
        "size_divisor": 32,
        "read_from": [
            "architecture YAML",
            "https://docs.ultralytics.com/models/yolo11",
            "https://docs.ultralytics.com/tasks/obb",
            "https://docs.ultralytics.com/reference/utils/checks/",
        ],
    }
    with pytest.raises(ValueError, match="size_divisor"):
        check_image_size(metadata["details"], 650)


def test_ultralytics_p6_inspection_records_no_default_input_size():
    """Use this function to verify a P6 model does not get the P3-P5 default size."""
    cfg = OmegaConf.create(
        {"architecture": {"id": "yolov8x-pose-p6.pt", "location": "ultralytics.YOLO"}}
    )
    _, metadata = UltralyticsAdapter().inspect(cfg)
    assert "input_size" not in metadata["details"]
    assert metadata["details"]["size_divisor"] == 64


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("# My model with P3/8 - P5/32 outputs", (640, 32)),
        ("# My model with P3/8 - P6/64 outputs", (None, 64)),
        ("# My model with P4/16 - P5/32 outputs", (640, 32)),
        ("# My model", (640, None)),  # the layer comments below do not count
    ],
)
def test_ultralytics_stride_comes_from_the_yaml_header(tmp_path, header, expected):
    path = tmp_path / "mine.yaml"
    path.write_text(f"{header}\nbackbone:\n  - [-1, 1, Conv, [64, 3, 2]] # 9-P6/64\n")
    size, stride = expected
    facts = {"input_size": [size] * 2 if size else None, "size_divisor": stride}
    assert _size_details(path, "detect") == {k: v for k, v in facts.items() if v}


def test_ultralytics_inspection_never_builds_a_model():
    cfg = OmegaConf.create(
        {"architecture": {"id": "yolo11n.pt", "location": "ultralytics.YOLO"}}
    )
    with mock.patch(
        "ultralytics.nn.tasks.BaseModel.__init__", autospec=True
    ) as constructor:
        _, metadata = UltralyticsAdapter().inspect(cfg)
    constructor.assert_not_called()
    assert metadata["details"]["size_divisor"] == 32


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
    assert "input_size" not in loaded.details
    assert "num_params" not in loaded.details
    merged = OmegaConf.merge(OmegaConf.structured(ModelConfig), loaded)
    assert merged.architecture.location_type.value == "url"
    assert merged.details.output_size == {"classes": 2}
    assert merged.details.input_size is None
    with pytest.raises(ValueError, match="overwrite=True"):
        write_model_config(tmp_path, "classifier", config)
    config["architecture"]["location_type"] = "bogus"
    with pytest.raises(Exception, match="import_path, url, hub_entrypoint"):
        write_model_config(tmp_path, "other", config)
