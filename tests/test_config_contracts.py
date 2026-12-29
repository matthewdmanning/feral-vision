"""Verify named Hydra recipes preserve executable configuration contracts."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest
from hydra import compose, initialize, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import ConfigCompositionException
from omegaconf import DictConfig, OmegaConf

from sightkit_learn.config.requirements import required_image_channels
from sightkit_learn.config.schema import ImageFit, LocationType
from sightkit_learn.config.store import register_configs
from sightkit_learn.models.architecture import meta_build, module_details
from sightkit_learn.models.register_model import get_adapter

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CONF_ROOT = _REPOSITORY_ROOT / "feral-vision" / "conf"
_CONF_ROOTS = (_CONF_ROOT, _REPOSITORY_ROOT / "src" / "templates" / "conf")
_CANONICAL_RECIPE = _CONF_ROOT / "runs" / "detection.yaml"
_REQUIRED_CONCERNS = frozenset(
    {"data", "model", "train", "inference", "tracking", "augmentation"}
)


def _recipe_paths() -> tuple[Path, ...]:
    """Return every complete executable recipe path."""
    return tuple(sorted((_CONF_ROOT / "runs").glob("*.yaml")))


def _config_name(path: Path) -> str:
    """Convert a configuration file path into Hydra's extension-free name."""
    return path.relative_to(_CONF_ROOT).with_suffix("").as_posix()


def _compose_recipe(path: Path, overrides: list[str] | None = None) -> DictConfig:
    """Compose one complete recipe after registering the structured schemas."""
    with initialize(version_base=None, config_path="../feral-vision/conf"):
        return compose(config_name=_config_name(path), overrides=overrides or [])


def _resolve_dotted_name(dotted_name: str) -> object:
    """Resolve one module-qualified object without instantiating it."""
    module_name, separator, attribute_name = dotted_name.rpartition(".")
    assert separator, f"location must be a dotted import path: {dotted_name!r}"
    return getattr(import_module(module_name), attribute_name)


@pytest.fixture(autouse=True)
def _registered_and_isolated_hydra() -> None:
    """Register schemas and clear Hydra state around each composition test."""
    register_configs()
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


# ---------------------------------------------------------------------------
# Run Recipes — complete and reproducible configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe_path", _recipe_paths(), ids=_config_name)
def test_recipe_composes_without_missing_values(recipe_path: Path) -> None:
    """Every supported recipe resolves all required configuration concerns."""
    cfg = _compose_recipe(recipe_path)
    resolved_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    assert _REQUIRED_CONCERNS <= set(cfg)
    assert isinstance(resolved_config, dict)
    assert type(resolved_config["train"]["seed"]) is int


@pytest.mark.parametrize("recipe_path", _recipe_paths(), ids=_config_name)
def test_recipe_applies_valid_cli_overrides(recipe_path: Path) -> None:
    """Run Recipes accept valid structured CLI overrides for tunable values."""
    cfg = _compose_recipe(recipe_path, ["train.batch_size=3"])

    assert cfg.train.batch_size == 3


def test_recipe_rejects_unknown_structured_override() -> None:
    """The canonical Run Recipe rejects fields outside registered schemas."""
    with pytest.raises(
        ConfigCompositionException, match="Could not override 'train.nope'"
    ):
        _compose_recipe(_CANONICAL_RECIPE, ["train.nope=1"])


def test_recipe_requires_a_training_seed() -> None:
    """A run without a seed cannot be repeated, so null is not a value."""
    with pytest.raises(ConfigCompositionException, match="train.seed"):
        _compose_recipe(_CANONICAL_RECIPE, ["train.seed=null"])


def test_recipe_accepts_only_known_image_fits() -> None:
    """The image fit is a validated choice, read by its name."""
    cfg = _compose_recipe(_CANONICAL_RECIPE, ["data.fit=crop_to_box"])
    assert cfg.data.fit is ImageFit.crop_to_box

    with pytest.raises(ConfigCompositionException, match="data.fit"):
        _compose_recipe(_CANONICAL_RECIPE, ["data.fit=stretch"])


@pytest.mark.parametrize("conf_root", _CONF_ROOTS, ids=["production", "templates"])
def test_only_the_detection_recipe_pads(conf_root: Path) -> None:
    """Every other shipped recipe stretches its images."""
    with initialize_config_dir(version_base=None, config_dir=str(conf_root)):
        fits = {
            path.stem: compose(config_name=f"runs/{path.stem}").data.fit
            for path in (conf_root / "runs").glob("*.yaml")
        }

    padded = {name for name, fit in fits.items() if fit is ImageFit.pad}
    assert padded == {"detection"}
    assert set(fits.values()) <= {ImageFit.pad, ImageFit.resize}


def test_common_task_and_publication_options_are_hydra_overrides():
    """Existing recipes select a task and publication behavior without Python edits."""
    cfg = _compose_recipe(
        _CANONICAL_RECIPE,
        [
            "train.task=pose",
            "train.loss_mode=auto",
            "train.monitor=train_loss",
            "train.mode=min",
            "tracking.serialization_format=pickle",
            "tracking.model_name=selected-model",
        ],
    )

    assert cfg.train.task == "pose"
    assert cfg.train.loss_mode == "auto"
    assert cfg.tracking.serialization_format == "pickle"
    assert cfg.tracking.model_name == "selected-model"


def test_native_inference_options_are_hydra_overrides():
    """The existing schema configures an MLflow model and native calling options."""
    cfg = _compose_recipe(
        _CANONICAL_RECIPE,
        [
            "inference.model_uri=models:/vision@champion",
            "inference.call_mode=kwargs",
            "+inference.forward_kwargs={return_dict:true}",
            "+inference.load_kwargs={dst_path:/tmp/inference-cache}",
        ],
    )

    assert cfg.inference.model_uri == "models:/vision@champion"
    assert cfg.inference.call_mode == "kwargs"
    assert cfg.inference.forward_kwargs.return_dict is True
    assert cfg.inference.load_kwargs.dst_path == "/tmp/inference-cache"


# ---------------------------------------------------------------------------
# Model variants — source, location, and metadata ownership
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_path",
    sorted((_CONF_ROOT / "model").glob("*.yaml")),
    ids=lambda path: path.stem,
)
def test_model_variant_has_a_resolvable_source_location_and_schema(
    model_path: Path,
) -> None:
    """Each selectable model declares a source, identifier, and a location of its declared type."""
    cfg = _compose_recipe(_CANONICAL_RECIPE, [f"model={model_path.stem}"])
    architecture = cfg.model.architecture

    assert architecture.source
    assert architecture.id
    assert architecture.location
    assert "model_outputs" not in cfg.model
    assert "cv_task" not in cfg.model
    location_type = LocationType(architecture.location_type)
    if location_type is LocationType.import_path:
        assert _resolve_dotted_name(architecture.location) is not None
    elif location_type is LocationType.url:
        assert architecture.location.startswith("https://")
    else:
        assert architecture.location.isidentifier()
    if architecture.source != "local":
        adapter = get_adapter(architecture.source)
        assert adapter.location_type == location_type.value


@pytest.mark.parametrize(
    "model_path",
    [path for root in _CONF_ROOTS for path in sorted((root / "model").glob("*.yaml"))],
    ids=lambda path: path.relative_to(_REPOSITORY_ROOT).as_posix(),
)
def test_model_variant_declares_the_input_facts_of_its_model(
    model_path: Path,
) -> None:
    """The declared channels and size facts are those that the source states."""
    with initialize_config_dir(
        version_base=None, config_dir=str(model_path.parents[1])
    ):
        cfg = compose(
            config_name="runs/detection", overrides=[f"model={model_path.stem}"]
        )

    if cfg.model.architecture.source == "local":
        model_class = _resolve_dotted_name(cfg.model.architecture.location)
        facts = module_details(meta_build(model_class))
        size_facts = ()  # a class states no image size
    else:
        _, metadata = get_adapter(cfg.model.architecture.source).inspect(cfg.model)
        facts = metadata["details"]
        size_facts = (
            "input_size",
            "size_divisor",
            "fixed_input_size",
            "image_mean",
            "image_std",
        )

    assert required_image_channels(cfg) == facts["in_channels"]
    for name in size_facts:
        assert cfg.model.details[name] == facts.get(name)


@pytest.mark.parametrize(
    "model_path",
    [
        path
        for root in _CONF_ROOTS
        for path in sorted((root / "model").glob("*.yaml"))
        if OmegaConf.load(path).architecture.source == "ultralytics"
    ],
    ids=lambda path: path.relative_to(_REPOSITORY_ROOT).as_posix(),
)
def test_ultralytics_model_variant_links_its_official_docs(model_path: Path) -> None:
    """Each Ultralytics model config names the Ultralytics docs it was built from."""
    sources = OmegaConf.load(model_path).details.get("read_from") or []
    assert any(
        str(source).startswith("https://docs.ultralytics.com/") for source in sources
    )
