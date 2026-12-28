"""Verify training builders instantiate every selectable Hydra component."""

from __future__ import annotations

import math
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


# Epochs to run, then the learning rate as a fraction of the starting rate.
_SCHEDULES = {
    "cosine": (25, 0.5),  # Halfway through T_max=50.
    "linear": (1, 7 / 15),  # One of five steps from 1/3 to 1.
    "plateau": (12, 0.1),  # More than patience=10 epochs without improvement.
    "step": (10, 0.1),  # One step_size with gamma=0.1.
    "warmrestarts": (5, 0.5),  # Halfway through T_0=10.
}


@pytest.mark.parametrize("variant", _variant_names("train/scheduler"))
def test_scheduler_variants_change_the_learning_rate(
    image_model: torch.nn.Module, variant: str
) -> None:
    epochs, fraction = _SCHEDULES[variant]
    cfg = _compose_training_cfg(f"train/scheduler={variant}").train.scheduler
    optimizer = torch.optim.SGD(image_model.parameters(), lr=0.2)
    scheduler = build_scheduler(optimizer, cfg)

    for _ in range(epochs):
        optimizer.step()
        scheduler.step(*([1.0] if variant == "plateau" else []))

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.2 * fraction)


def test_build_scheduler_none_disables_scheduling(image_model: torch.nn.Module) -> None:
    optimizer_cfg = _compose_training_cfg("train/optim=adam").train.optim
    optimizer = build_optimizer(image_model.parameters(), optimizer_cfg)
    assert build_scheduler(optimizer, None) is None


_ZEROS = torch.zeros(1, 2, 2, 2)
# Two equally likely classes; the -100 pixel is ignored.
_CLASS_MASK = torch.tensor([[[0, 1], [1, -100]]])
_LOSS_VALUES = {
    "bce_with_logits": (_ZEROS, torch.ones(1, 2, 2, 2), math.log(2)),
    "cross_entropy": (_ZEROS, _CLASS_MASK, math.log(2)),
    "l1": (_ZEROS, torch.full((1, 2, 2, 2), 3.0), 3.0),
    "mse": (_ZEROS, torch.full((1, 2, 2, 2), 3.0), 9.0),
    "nll": (_ZEROS - math.log(2), _CLASS_MASK, math.log(2)),
}


@pytest.mark.parametrize("variant", _variant_names("train/loss_fn"))
def test_loss_variants_compute_their_mean_loss(variant: str) -> None:
    outputs, targets, expected = _LOSS_VALUES[variant]
    cfg = _compose_training_cfg(f"train/loss_fn={variant}").train.loss_fn

    loss = build_loss_fn(cfg)(outputs, targets)

    torch.testing.assert_close(loss, torch.tensor(expected))
