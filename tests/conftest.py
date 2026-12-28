"""Shared pytest fixtures for the test suite."""

import shutil
from pathlib import Path

import pytest
import torch
from mlflow import MlflowClient
from torch import nn

from sightkit_learn.data.dataset import AnnotationDataset
from sightkit_learn.io_utils import DatasetSource

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(params=[FIXTURE_ROOT, str(FIXTURE_ROOT)])
def fixture_dataset_root(request):
    return request.param


@pytest.fixture
def fixture_dataset(fixture_dataset_root):
    return AnnotationDataset(DatasetSource(fixture_dataset_root))


@pytest.fixture
def trainer_fixture_dataset():
    """Single-root dataset fixture for tests that don't exercise DatasetSource's
    Path-vs-str root contract (see the parametrized fixture_dataset for that).
    """
    return AnnotationDataset(DatasetSource(FIXTURE_ROOT))


@pytest.fixture(scope="session")
def mlflow_database_template(tmp_path_factory) -> Path:
    """Create one empty MLflow database; its schema migrations take about a second."""
    path = tmp_path_factory.mktemp("mlflow") / "template.db"
    uri = f"sqlite:///{path}"
    MlflowClient(tracking_uri=uri, registry_uri=uri).search_experiments()
    return path


@pytest.fixture
def mlflow_database_uri(mlflow_database_template: Path, tmp_path: Path) -> str:
    """Give each test its own copy of the empty MLflow database."""
    path = shutil.copyfile(mlflow_database_template, tmp_path / "mlflow.db")
    return f"sqlite:///{path}"


@pytest.fixture
def mask_to_tensor():
    def _mask_to_tensor(annotations):
        return torch.from_numpy(annotations[0].mask).long()

    return _mask_to_tensor


@pytest.fixture
def image_model_factory():
    """Build tiny 2D image models and release their test state after each test."""
    models: list[nn.Module] = []

    def _factory(
        in_channels: int = 3, out_channels: int = 2, bias: bool = True
    ) -> nn.Conv2d:
        model = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        models.append(model)
        return model

    yield _factory

    for model in models:
        model.zero_grad(set_to_none=True)
        model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def image_model(image_model_factory):
    """Fresh default 2D image model for tests that only need parameters."""
    return image_model_factory()
