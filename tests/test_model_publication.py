"""Model publication preserves native CV contracts without running project inference."""

from collections import OrderedDict
from unittest.mock import create_autospec

import mlflow
import pytest
import torch
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation import FCN

from sightkit_learn.training.tracking import log_hardware, log_model


@pytest.mark.parametrize("publication_fails", [False, True])
def test_publication_restores_frozen_submodule_modes(
    tmp_path, monkeypatch, publication_fails
):
    """Frozen BatchNorm remains in evaluation mode when its parent resumes training."""
    model = nn.Sequential(nn.Conv2d(3, 2, 1), nn.BatchNorm2d(2))
    model[1].eval()
    modes = [module.training for module in model.modules()]
    path = tmp_path / "best.pt"
    torch.save(model.state_dict(), path)
    publication = create_autospec(mlflow.pytorch.log_model, return_value="logged-model")
    if publication_fails:
        publication.side_effect = ConnectionError("offline")
    monkeypatch.setattr(mlflow.pytorch, "log_model", publication)

    if publication_fails:
        with pytest.raises(ConnectionError, match="offline"):
            log_model(model, path)
    else:
        log_model(model, path)

    assert [module.training for module in model.modules()] == modes


def test_publication_logs_selected_weights_without_running_the_model(
    tmp_path, monkeypatch
):
    """Publishing serializes the checkpoint's weights and never calls the model."""
    model = nn.Conv2d(3, 2, 1)
    path = tmp_path / "selected.pt"
    torch.save(model.state_dict(), path)
    selected = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1)
    current = model.weight.detach().clone()
    forward = create_autospec(model.forward)
    monkeypatch.setattr(model, "forward", forward)
    observed = []

    def record(pytorch_model, **kwargs):
        observed.append(pytorch_model.weight.detach().clone())
        return "logged-model"

    publication = create_autospec(mlflow.pytorch.log_model, side_effect=record)
    monkeypatch.setattr(mlflow.pytorch, "log_model", publication)

    result = log_model(model, path)

    assert result == "logged-model"
    publication.assert_called_once_with(
        model,
        name="pytorch_model",
        serialization_format="pickle",
        input_example=None,
        signature=None,
        registered_model_name=None,
        pip_requirements=None,
    )
    forward.assert_not_called()
    torch.testing.assert_close(observed[0], selected)
    torch.testing.assert_close(model.weight, current)
    assert model.training


def test_native_mlflow_roundtrip_preserves_semantic_segmentation_output(
    tmp_path, mlflow_database_uri
):
    """A real structured-output model is logged without an example and reloads natively."""
    backbone = IntermediateLayerGetter(
        nn.Sequential(OrderedDict(conv=nn.Conv2d(3, 3, 1))),
        return_layers={"conv": "out"},
    )
    model = FCN(backbone, nn.Conv2d(3, 2, 1))
    path = tmp_path / "best.pt"
    torch.save(model.state_dict(), path)
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(mlflow_database_uri)
    try:
        experiment = mlflow.set_experiment("structured-publication")
        with mlflow.start_run(experiment_id=experiment.experiment_id):
            info = log_model(model, path, pip_requirements=["torch", "torchvision"])
        restored = mlflow.pytorch.load_model(info.model_uri)
    finally:
        mlflow.set_tracking_uri(previous_uri)

    images = torch.ones(2, 3, 8, 8)
    model.eval()
    with torch.no_grad():
        expected = model(images)
        actual = restored(images)
    assert set(actual) == {"out"}
    torch.testing.assert_close(actual, expected)


def test_publication_failure_restores_caller_weights_and_mode(tmp_path, monkeypatch):
    """A failed MLflow operation leaves the caller's in-memory training model intact."""
    model = nn.Conv2d(3, 2, 1)
    path = tmp_path / "selected.pt"
    torch.save(model.state_dict(), path)
    with torch.no_grad():
        model.weight.add_(1)
    current = {key: value.clone() for key, value in model.state_dict().items()}
    publication = create_autospec(
        mlflow.pytorch.log_model, side_effect=ConnectionError("offline")
    )
    monkeypatch.setattr(mlflow.pytorch, "log_model", publication)

    with pytest.raises(ConnectionError, match="offline"):
        log_model(model, path)

    torch.testing.assert_close(model.state_dict(), current)
    assert model.training


def test_publication_registers_provider_ids_under_valid_mlflow_names(tmp_path):
    """Provider ids such as ``org/model`` must not break registry publication."""
    model = nn.Conv2d(3, 2, 1)
    path = tmp_path / "best.pt"
    torch.save(model.state_dict(), path)
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'tracking.db'}")
    try:
        experiment = mlflow.set_experiment("provider-ids")
        with mlflow.start_run(experiment_id=experiment.experiment_id) as run:
            log_model(model, path, registered_model_name="org/model:v1")
        tags = mlflow.MlflowClient().get_run(run.info.run_id).data.tags
        restored = mlflow.pytorch.load_model("models:/org--model--v1/1")
    finally:
        mlflow.set_tracking_uri(previous_uri)

    assert tags["registered_model_name"] == "org--model--v1"
    torch.testing.assert_close(restored.weight, model.weight)


def test_training_runs_record_the_hardware_that_sets_their_results(tmp_path):
    """A seed repeats a run only on the same hardware and software, so each is a tag."""
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'tracking.db'}")
    try:
        experiment = mlflow.set_experiment("hardware")
        with mlflow.start_run(experiment_id=experiment.experiment_id) as run:
            log_hardware("cpu")
        tags = mlflow.MlflowClient().get_run(run.info.run_id).data.tags
    finally:
        mlflow.set_tracking_uri(previous_uri)

    assert tags["hardware.device"] == "cpu"
    assert tags["hardware.gpu"] == "none"
    assert tags["hardware.cpu_capability"] == torch.backends.cpu.get_cpu_capability()
    assert tags["hardware.cpu_threads"] == str(torch.get_num_threads())
    assert tags["hardware.torch"] == torch.__version__
    assert tags["hardware.cuda"] == (torch.version.cuda or "none")
    assert {"hardware.cudnn", "hardware.platform"} <= set(tags)


def test_hardware_is_not_recorded_without_an_active_run():
    """Without a run there is nowhere to record, so nothing is logged."""
    assert mlflow.active_run() is None
    log_hardware("cpu")
