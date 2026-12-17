"""Hydra entrypoint for the Data workflow: acquire one configured source.

Select the source with ``--config-name acquisition/<source>``, for example::

    uv run python feral-vision/scripts/acquire.py \
        --config-name acquisition/atrw_reid_train dry_run=false

``dry_run=true`` prints the plan and fetches nothing. See
``conf/acquisition/README.md`` for adding a source.
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf

from sightkit_learn.config.store import register_configs
from sightkit_learn.data.acquisition import acquire, acquisition_plan

register_configs()


def run(cfg: DictConfig) -> dict | Path:
    """Report the plan on a dry run; otherwise acquire the configured Dataset.

    Parameters
    ----------
    cfg : DictConfig
        The ``acquisition`` node of the composed configuration.

    Returns
    -------
    dict or Path
        The plan on a dry run, otherwise the Dataset root.
    """
    workspace = Path(to_absolute_path(cfg.workspace))
    sources = OmegaConf.to_container(cfg.sources, resolve=True)
    if cfg.dry_run:
        plan = acquisition_plan(name=cfg.name, sources=sources, workspace=workspace)
        plan["converter"] = cfg.converter._target_
        print(json.dumps(plan, indent=2))
        return plan
    return acquire(
        name=cfg.name,
        license=cfg.license,
        sources=sources,
        converter=instantiate(cfg.converter),
        workspace=workspace,
        timeout=cfg.timeout_seconds,
    )


@hydra.main(version_base=None, config_path="../conf", config_name=None)
def main(cfg: DictConfig) -> None:
    """Compose an acquisition config and run its ``acquisition`` node."""
    run(cfg.acquisition)


if __name__ == "__main__":
    main()
