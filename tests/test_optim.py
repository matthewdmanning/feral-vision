"""Verify training builders instantiate every selectable Hydra component."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import get_class
from omegaconf import DictConfig

from sightkit_learn.config.store import register_configs
from sightkit_learn.training.optim import (
    build_loss_fn,
    build_optimizer,
    build_scheduler,
)

_CONF_ROOT = Path(__file__).resolve().parents[1] / "feral-vision" / "conf"


def _variant_names(group: str) -> tuple[str, ...]:
    """Return selectable YAML variant names for one training component group."""
    return tuple(path.stem for path in sorted((_CONF_ROOT / group).glob("*.yaml")))


@lru_cache
def _compose_training_cfg(override: str) -> DictConfig:
    """Compose the canonical Run Recipe with one override; callers only read it."""
    with initialize(version_base=None, config_path="../feral-vision/conf"):
        return compose(config_name="runs/detection", overrides=[override])


@pytest.fixture(autouse=True)
def _registered_and_isolated_hydra() -> None:
    """Register schemas and clear global Hydra state around each composition."""
    register_configs()
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


@pytest.fixture(params=_variant_names("train/optim"))
def optimizer_cfg(request: pytest.FixtureRequest) -> DictConfig:
    """Provide each selectable optimizer configuration from the real config tree."""
    return _compose_training_cfg(f"train/optim={request.param}").train.optim


def test_build_optimizer_binds_real_variant_and_updates_image_model(
    image_model: torch.nn.Module, optimizer_cfg: DictConfig
) -> None:
    optimizer = build_optimizer(image_model.parameters(), optimizer_cfg)
    parameters_before = [
        parameter.detach().clone() for parameter in image_model.parameters()
    ]

    image_model(torch.ones(1, 3, 8, 8)).square().mean().backward()
    optimizer.step()

    assert isinstance(optimizer, get_class(optimizer_cfg._target_))
    assert any(
        not torch.equal(before, after)
        for before, after in zip(parameters_before, image_model.parameters())
    )


@pytest.mark.parametrize("variant", _variant_names("train/scheduler"))
def test_build_scheduler_returns_the_configured_type(
    image_model: torch.nn.Module, variant: str
) -> None:
    cfg = _compose_training_cfg(f"train/scheduler={variant}").train.scheduler
    optimizer = torch.optim.SGD(image_model.parameters(), lr=0.2)

    scheduler = build_scheduler(optimizer, cfg)

    assert isinstance(scheduler, get_class(cfg._target_))
    assert scheduler.optimizer is optimizer


def test_build_scheduler_none_disables_scheduling(image_model: torch.nn.Module) -> None:
    optimizer_cfg = _compose_training_cfg("train/optim=adam").train.optim
    optimizer = build_optimizer(image_model.parameters(), optimizer_cfg)
    assert build_scheduler(optimizer, None) is None


_CLASS_INDEX_LOSSES = {"cross_entropy", "nll"}


@pytest.mark.parametrize("variant", _variant_names("train/loss_fn"))
def test_loss_variants_accept_segmentation_batches_and_return_a_scalar(
    variant: str,
) -> None:
    """Outputs are (B, C, H, W); targets are class masks or match the outputs."""
    outputs = torch.zeros(2, 3, 8, 8)
    if variant in _CLASS_INDEX_LOSSES:
        targets = torch.zeros(2, 8, 8, dtype=torch.long)
    else:
        targets = torch.zeros(2, 3, 8, 8)
    cfg = _compose_training_cfg(f"train/loss_fn={variant}").train.loss_fn

    loss = build_loss_fn(cfg)(outputs, targets)

    assert loss.shape == ()
    assert loss.dtype == torch.float32
