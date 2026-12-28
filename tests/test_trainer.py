"""Integration tests for the dependency-injected Trainer training loop.

Uses real nn.Module/optimizer/scheduler instances throughout (no mocks). The
validation-metric tests use the real fixture-backed AnnotationDataset from
conftest.py (trainer_fixture_dataset) rather than a stand-in, to exercise
Trainer.fit's actual val_dataset contract end to end.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from unittest.mock import create_autospec

import mlflow
import pytest
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sightkit_learn.data.annotations import BBoxAnnotation
from sightkit_learn.training.optim import build_loss_fn, build_optimizer
from sightkit_learn.training.trainer import Trainer
from sightkit_learn.training.tracking import active_mlflow_run


def test_active_run_keeps_its_tracking_store_and_experiment(tmp_path, tracking_uri):
    """A caller-owned run remains usable when a recipe supplies different tracking settings."""
    client = mlflow.MlflowClient(tracking_uri)
    experiment = client.create_experiment(
        "caller-owned", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    cfg = OmegaConf.create(
        {
            "tracking": {
                "tracking_uri": f"sqlite:///{tmp_path / 'another.db'}",
                "experiment_name": "recipe-experiment",
            }
        }
    )
    with mlflow.start_run(experiment_id=experiment) as run:
        try:
            with active_mlflow_run(cfg):
                assert mlflow.get_tracking_uri() == tracking_uri
                assert mlflow.active_run().info.run_id == run.info.run_id
                mlflow.log_param("caller_run_preserved", True)
            assert mlflow.active_run().info.run_id == run.info.run_id
        finally:
            mlflow.set_tracking_uri(tracking_uri)
    assert client.get_run(run.info.run_id).data.params["caller_run_preserved"] == "True"


@pytest.fixture
def tracking_uri(mlflow_database_uri: str):
    """Restore the caller's MLflow tracking URI after each local integration test."""
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(mlflow_database_uri)
    try:
        yield mlflow_database_uri
    finally:
        mlflow.set_tracking_uri(previous)


def _make_cfg(epochs: int) -> DictConfig:
    """Build the minimal real Hydra configuration consumed by training."""
    return OmegaConf.create({"train": {"epochs": epochs}})


def _tiny_dataloader(
    n: int = 4, channels: int = 3, classes: int = 2, image_size: int = 8
):
    """Build real PyTorch batches of two-dimensional images and targets."""
    dataset = TensorDataset(
        torch.randn(n * 2, channels, image_size, image_size),
        torch.randn(n * 2, classes, image_size, image_size),
    )
    return DataLoader(dataset, batch_size=2)


def _build_trainer(tmp_path: Path, epochs: int = 2) -> Trainer:
    model = nn.Conv2d(3, 2, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    return Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=nn.MSELoss(),
        cfg=_make_cfg(epochs),
        best_model_path=tmp_path / "best.pt",
    )


class _ValLenTrainer(Trainer):
    """Trainer whose _validate reports the real val_dataset's length as a metric."""

    def _validate(self, dataset) -> dict[str, float]:
        return {"val_len": float(len(dataset))}


class _BestModelTrainer(Trainer):
    """Produces a deliberately worse final epoch for artifact-selection tests."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._epoch = 0

    def _train_one_epoch(self, dataloader) -> float:
        with torch.no_grad():
            self.model.weight.fill_(float(self._epoch + 1))
        self._epoch += 1
        return float(self._epoch)


@pytest.mark.parametrize("epochs", [1, 2, 5])
def test_fit_runs_and_returns_history_for_each_epoch(tmp_path, epochs):
    trainer = _build_trainer(tmp_path, epochs=epochs)
    history = trainer.fit(_tiny_dataloader())
    assert isinstance(history, dict)
    assert len(history["train_loss"]) == epochs
    assert all(math.isfinite(loss) for loss in history["train_loss"])
    assert math.isfinite(history["best_loss"])


def test_fit_best_loss_is_minimum_train_loss_when_no_validation(tmp_path):
    trainer = _build_trainer(tmp_path, epochs=5)
    history = trainer.fit(_tiny_dataloader())
    assert history["best_loss"] == min(history["train_loss"])


def test_fit_writes_best_checkpoint(tmp_path):
    best_path = tmp_path / "best.pt"
    trainer = _build_trainer(tmp_path, epochs=1)
    trainer.fit(_tiny_dataloader())
    assert best_path.exists()
    state = torch.load(best_path)
    assert "weight" in state
    assert "bias" in state


def test_fit_creates_nested_parent_dir_for_checkpoint(tmp_path):
    nested = tmp_path / "nested" / "registry" / "best.pt"
    model = nn.Conv2d(3, 2, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=nn.MSELoss(),
        cfg=_make_cfg(1),
        best_model_path=nested,
    )
    trainer.fit(_tiny_dataloader())
    assert nested.exists()


@pytest.mark.parametrize("serialization_format", ["pickle", "pt2"])
def test_fit_tracks_dataset_artifact_lineage_and_best_checkpoint(
    tmp_path, tracking_uri, serialization_format
):
    """MLflow records the exact Dataset Artifact manifest used by training."""
    artifact_root = tmp_path / "artifacts"
    client = mlflow.tracking.MlflowClient(tracking_uri)
    experiment_id = client.create_experiment(
        "trainer-tests", artifact_location=artifact_root.as_uri()
    )
    data_root = tmp_path / "data"
    data_root.mkdir()
    dataset_manifest = data_root / "dataset-artifact.json"
    dataset_manifest.write_text(
        json.dumps(
            {
                "dataset": "trainer-fixture",
                "source": "test",
                "provenance": {"revision": "immutable-test-version"},
            },
            sort_keys=True,
        )
        + "\n"
    )
    expected_manifest_sha256 = hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()
    cfg = OmegaConf.create(
        {
            "train": {"epochs": 1},
            "data": {"root": str(data_root)},
            "model": {"architecture": {"id": "trainer-test-model"}},
            "tracking": {
                "tracking_uri": tracking_uri,
                "experiment_name": "trainer-tests",
                "model_name": "hydra-selected-model",
                "serialization_format": serialization_format,
                "pip_requirements": ["torch"],
                "input_example": {
                    "_target_": "numpy.ones",
                    "_convert_": "all",
                    "shape": [2, 3, 8, 8],
                    "dtype": "float32",
                },
            },
        }
    )
    best_path = tmp_path / "best.pt"
    model = nn.Conv2d(3, 2, kernel_size=1)
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        loss_fn=nn.MSELoss(),
        cfg=cfg,
        best_model_path=best_path,
    )

    dataloader = [(torch.randn(2, 3, 8, 8), torch.randn(2, 2, 8, 8))]
    trainer.fit(dataloader)

    mlmodel_files = list(artifact_root.rglob("MLmodel"))
    assert len(mlmodel_files) == 1
    model_metadata = yaml.safe_load(mlmodel_files[0].read_text())
    assert model_metadata["signature"] is not None
    assert model_metadata["saved_input_example_info"] is not None
    requirements = mlmodel_files[0].with_name("requirements.txt").read_text()
    assert "torch" in requirements.splitlines()
    run = client.search_runs([experiment_id])[0]
    assert run.data.params["dataset_artifact_sha256"] == expected_manifest_sha256
    logged_manifests = list(artifact_root.rglob("dataset-artifact.json"))
    assert len(logged_manifests) == 1
    assert logged_manifests[0].read_bytes() == dataset_manifest.read_bytes()
    resolved_configs = list(artifact_root.rglob("resolved_config.json"))
    assert len(resolved_configs) == 1
    assert json.loads(resolved_configs[0].read_text()) == OmegaConf.to_container(
        cfg, resolve=True
    )
    logged_models = client.search_logged_models(experiment_ids=[experiment_id])
    assert len(logged_models) == 1
    assert logged_models[0].name == "hydra-selected-model"
    model_versions = client.search_model_versions("name = 'trainer-test-model'")
    assert len(model_versions) == 1
    assert model_versions[0].run_id == run.info.run_id


def test_fit_logs_best_model_weights_not_final_epoch_weights(tmp_path, tracking_uri):
    """MLflow stores only the selected best model artifact for a run."""
    artifact_root = tmp_path / "artifacts"
    client = mlflow.tracking.MlflowClient(tracking_uri)
    experiment_id = client.create_experiment(
        "best-model-tests", artifact_location=artifact_root.as_uri()
    )
    cfg = OmegaConf.create(
        {
            "train": {"epochs": 2},
            "data": {"root": str(tmp_path)},
            "tracking": {
                "tracking_uri": tracking_uri,
                "experiment_name": "best-model-tests",
            },
        }
    )
    model = nn.Conv2d(3, 1, kernel_size=1, bias=False)
    trainer = _BestModelTrainer(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        loss_fn=nn.MSELoss(),
        cfg=cfg,
        best_model_path=tmp_path / "best.pt",
    )

    trainer.fit([])

    run = client.search_runs([experiment_id])[0]
    logged_losses = client.get_metric_history(run.info.run_id, "train_loss")
    assert sorted((metric.step, metric.value) for metric in logged_losses) == [
        (0, 1.0),
        (1, 2.0),
    ]
    assert run.info.status == "FINISHED"
    mlmodel_file = next(artifact_root.rglob("MLmodel"))
    logged_model = mlflow.pytorch.load_model(str(mlmodel_file.parent))
    input_example = torch.ones(2, 3, 8, 8)
    torch.testing.assert_close(
        logged_model(input_example), torch.full((2, 1, 8, 8), 3.0)
    )
    torch.testing.assert_close(
        trainer.model(input_example), torch.full((2, 1, 8, 8), 6.0)
    )


@pytest.mark.parametrize(("epochs", "gamma"), [(1, 0.5), (2, 0.5), (3, 0.1)])
def test_scheduler_steps_once_per_epoch(tmp_path, epochs, gamma):
    model = nn.Conv2d(3, 2, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=gamma)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=nn.MSELoss(),
        cfg=_make_cfg(epochs),
        scheduler=scheduler,
        best_model_path=tmp_path / "best.pt",
    )
    trainer.fit(_tiny_dataloader())
    expected_lr = 0.1 * (gamma**epochs)
    assert math.isclose(optimizer.param_groups[0]["lr"], expected_lr, rel_tol=1e-6)


def test_base_validate_returns_empty_dict_and_falls_back_to_train_loss(
    tmp_path, trainer_fixture_dataset
):
    trainer = _build_trainer(tmp_path, epochs=3)
    history = trainer.fit(_tiny_dataloader(), val_dataset=trainer_fixture_dataset)
    assert set(history) == {"train_loss", "best_loss"}
    assert history["best_loss"] == min(history["train_loss"])


def test_checkpoint_and_plateau_scheduler_use_independent_named_metrics(
    tmp_path, trainer_fixture_dataset, monkeypatch
):
    """Maximize checkpoint accuracy while the scheduler minimizes validation loss."""
    model = nn.Conv2d(3, 2, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=0, factor=0.5
    )
    trainer = Trainer(
        model,
        optimizer,
        loss_fn=nn.MSELoss(),
        cfg=_make_cfg(2),
        scheduler=scheduler,
        monitor="accuracy",
        mode="max",
        scheduler_monitor="validation_loss",
        best_model_path=tmp_path / "best.pt",
    )
    validation = create_autospec(
        trainer._validate,
        side_effect=[
            {"unrelated": 100.0, "accuracy": 0.4, "validation_loss": 1.0},
            {"unrelated": 50.0, "accuracy": 0.8, "validation_loss": 2.0},
        ],
    )
    monkeypatch.setattr(trainer, "_validate", validation)

    history = trainer.fit(_tiny_dataloader(), val_dataset=trainer_fixture_dataset)

    assert history["best_loss"] == 0.8
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert scheduler.best == 1.0
    torch.testing.assert_close(
        torch.load(trainer.best_model_path, weights_only=True), model.state_dict()
    )


@pytest.mark.parametrize("epochs", [1, 3])
def test_validate_metric_is_tracked_per_epoch_using_real_dataset(
    tmp_path, trainer_fixture_dataset, epochs
):
    model = nn.Conv2d(3, 2, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer = _ValLenTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=nn.MSELoss(),
        cfg=_make_cfg(epochs),
        best_model_path=tmp_path / "best.pt",
    )
    history = trainer.fit(_tiny_dataloader(), val_dataset=trainer_fixture_dataset)
    assert history["val_len"] == [float(len(trainer_fixture_dataset))] * epochs


def test_validate_metric_drives_checkpoint_selection_over_train_loss(
    tmp_path, trainer_fixture_dataset
):
    model = nn.Conv2d(3, 2, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer = _ValLenTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=nn.MSELoss(),
        cfg=_make_cfg(1),
        best_model_path=tmp_path / "best.pt",
    )
    trainer.fit(_tiny_dataloader(), val_dataset=trainer_fixture_dataset)
    assert trainer.best_loss == float(len(trainer_fixture_dataset))


def _write_yolo_txt(
    path: Path, rows: list[tuple[int, float, float, float, float]]
) -> None:
    """Write a YOLO-format annotation file with one ``class x y w h`` row per line."""
    lines = [" ".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines))


def _make_bbox_train_cfg(
    batch_size: int = 2,
    optim_target: str = "torch.optim.Adam",
    lr: float = 0.05,
    loss_fn_target: str = "torch.nn.MSELoss",
) -> DictConfig:
    """Return the real optimizer/loss config shape used by Trainer tests."""
    return OmegaConf.create(
        {
            "train": {
                "epochs": 2,
                "batch_size": batch_size,
                "optim": {
                    "_target_": optim_target,
                    "_partial_": True,
                    "lr": lr,
                },
                "loss_fn": {
                    "_target_": loss_fn_target,
                    "reduction": "mean",
                },
            }
        }
    )


def _bbox_dataloader(
    target_boxes: torch.Tensor,
    cfg: DictConfig,
    image_size: int,
    n_batches: int = 2,
):
    """Build batches whose target boxes come from real parsed annotations."""
    batch_size = cfg.train.batch_size
    sample_count = batch_size * n_batches
    dataset = TensorDataset(
        torch.randn(sample_count, 3, image_size, image_size),
        target_boxes.unsqueeze(0).expand(sample_count, -1, -1),
    )
    return DataLoader(dataset, batch_size=batch_size)


@pytest.mark.parametrize(
    ("in_channels", "num_boxes", "box_format", "image_size"),
    [(3, 1, "cxcywh", 8), (3, 3, "xyxy", 16), (1, 2, "cxcywh", 20)],
)
def test_bbox_net_output_shape_matches_num_boxes(
    bbox_net_factory, in_channels, num_boxes, box_format, image_size
):
    cfg = _make_bbox_train_cfg()
    net = bbox_net_factory(
        in_channels=in_channels, num_boxes=num_boxes, box_format=box_format
    )
    out = net(torch.randn(cfg.train.batch_size, in_channels, image_size, image_size))
    assert out.shape == (cfg.train.batch_size, num_boxes, 4)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("invalid_format", ["not_a_format", "", "CXCYWH"])
def test_bbox_net_factory_rejects_invalid_box_format(bbox_net_factory, invalid_format):
    with pytest.raises(ValueError, match="box_format"):
        bbox_net_factory(box_format=invalid_format)


@pytest.mark.parametrize(
    ("box_format", "batch_size", "optim_target", "loss_fn_target", "rows"),
    [
        (
            "cxcywh",
            2,
            "torch.optim.Adam",
            "torch.nn.MSELoss",
            [(0, 0.5, 0.5, 0.2, 0.2)],
        ),
        (
            "xyxy",
            3,
            "torch.optim.SGD",
            "torch.nn.L1Loss",
            [(0, 0.5, 0.5, 0.2, 0.2), (1, 0.25, 0.75, 0.1, 0.3)],
        ),
        (
            "cxcywh",
            4,
            "torch.optim.AdamW",
            "torch.nn.MSELoss",
            [
                (0, 0.1, 0.1, 0.05, 0.05),
                (1, 0.9, 0.9, 0.05, 0.05),
                (2, 0.5, 0.5, 0.3, 0.3),
            ],
        ),
    ],
)
def test_fit_trains_bbox_net_toward_real_annotation_boxes(
    tmp_path,
    bbox_net_factory,
    box_format,
    batch_size,
    optim_target,
    loss_fn_target,
    rows,
):
    cfg = _make_bbox_train_cfg(
        batch_size=batch_size, optim_target=optim_target, loss_fn_target=loss_fn_target
    )
    ann_path = tmp_path / "boxes.txt"
    _write_yolo_txt(ann_path, rows)
    target = torch.from_numpy(BBoxAnnotation(path=ann_path).load().boxes)

    model = bbox_net_factory(num_boxes=len(rows), box_format=box_format)
    optimizer = build_optimizer(model.parameters(), cfg.train.optim)
    loss_fn = build_loss_fn(cfg.train.loss_fn)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        cfg=cfg,
        best_model_path=tmp_path / "best.pt",
    )
    params_before = [p.clone() for p in model.parameters()]

    history = trainer.fit(_bbox_dataloader(target, cfg, image_size=16))

    assert len(history["train_loss"]) == cfg.train.epochs
    assert all(math.isfinite(loss) for loss in history["train_loss"])
    assert any(
        not torch.equal(before, after)
        for before, after in zip(params_before, model.parameters())
    )
