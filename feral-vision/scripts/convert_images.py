"""Hydra entrypoint for the Data workflow: convert images for the built-in loader.

Select the output format with ``--config-name conversion/png`` or
``conversion/jpeg``, and name both workspaces, for example::

    uv run python feral-vision/scripts/convert_images.py \
        --config-name conversion/png \
        conversion.source=data/raw/pets conversion.destination=data/raw/pets_png

See ``conf/conversion/README.md`` for the settings.
"""

from __future__ import annotations

from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from sightkit_learn.config.store import register_configs
from sightkit_learn.data.image_conversion import convert_images

register_configs()


def run(cfg: DictConfig) -> Path:
    """Convert the images of the configured workspace.

    Parameters
    ----------
    cfg : DictConfig
        The ``conversion`` node of the composed configuration.

    Returns
    -------
    Path
        The converted Dataset root.
    """
    return convert_images(
        Path(to_absolute_path(cfg.source)),
        Path(to_absolute_path(cfg.destination)),
        image_format=cfg.format,
        quality=cfg.quality,
        accept_loss=list(cfg.accept_loss),
    )


@hydra.main(version_base=None, config_path="../conf", config_name=None)
def main(cfg: DictConfig) -> None:
    """Compose a conversion config and run its ``conversion`` node."""
    run(cfg.conversion)


if __name__ == "__main__":
    main()
