"""Source adapter base class.

Each model source (local file, cloud storage, online hub) has a concrete subclass
in this package. The training loop and registry workflow use the concrete class directly.

### Model Loading (training loop)
- ``fetch(cfg) -> nn.Module``

### Model Registering
- ``inspect(cfg) -> (ModelProperties, metadata)``
"""

from __future__ import annotations

from collections.abc import Iterable
from omegaconf import DictConfig
from torch import nn

from sightkit_learn.models.ModelProperties import ModelProperties
from sightkit_learn.tasks import CVTask


class SourceAdapter:
    """Read models of one provider: list, load, and describe them."""

    discovery_filters = frozenset({"model_id", "architecture_location", "cv_task"})
    # How this source's architecture.location is read (schema LocationType value).
    location_type = "import_path"
    # Filters whose valid values are a fixed set, reported to MCP clients.
    # Every source reports project tasks in a cv_task list on each candidate.
    filter_values: dict[str, tuple[str, ...]] = {
        "cv_task": tuple(task.value for task in CVTask)
    }

    def default_location(self, model_id: str) -> str | None:
        """Use this function to choose architecture.location when inspection names none."""
        return None

    def list_models(
        self,
        *,
        query: str | None = None,
        repository: str | None = None,
        cv_task: str | None = None,
    ) -> Iterable[dict]:
        """Use this function to discover provider model identifiers and inspection locations.

        Parameters
        ----------
        cv_task : str, optional
            Project task value. Adapters may use it to narrow a provider query;
            the caller still filters candidates on their ``cv_task`` list.

        Returns
        -------
        Iterable[dict]
            Candidates containing model_id, architecture_location and cv_task (a
            list of project task values, empty when unknown). Discovery does not
            choose starting weights or save registry entries.
        """
        raise NotImplementedError("this adapter does not implement model discovery")

    def fetch(self, cfg: DictConfig) -> nn.Module:
        """Return the configured model, with its weights when the config selects them."""
        raise NotImplementedError

    def inspect(self, cfg: DictConfig) -> tuple[ModelProperties, dict]:
        """Return (ModelProperties, extra_metadata).

        extra_metadata holds provider facts useful for training setup, such as
        class information, available weights and constructor documentation.
        Its optional ``details`` dict holds ``ArchitectureDetails`` fields.
        Inspection must not load weights, build a model, or execute downloaded
        repository code: facts come from what the provider documents.
        """
        raise NotImplementedError
