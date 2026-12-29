"""Compare one Run Recipe with its model, without a cloud call or a Dataset.

Run the same recipe checks as deployment preflight while you write the recipe,
before you build a training image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hydra import compose, initialize_config_dir

from sightkit_learn.config.requirements import (
    Finding,
    check_recipe_model,
    required_image_channels,
)
from sightkit_learn.config.store import register_configs

CONF = Path(__file__).resolve().parents[1] / "conf"


def main(argv: list[str] | None = None) -> int:
    """Print one line for each check; return 1 when the recipe does not fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recipe",
        choices=sorted(path.stem for path in (CONF / "runs").glob("*.yaml")),
        help="Recipe file name in conf/runs/, without .yaml.",
    )
    parser.add_argument(
        "overrides", nargs="*", help="Hydra overrides, such as data.image_size=320."
    )
    args = parser.parse_args(argv)

    register_configs()
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        cfg = compose(config_name=f"runs/{args.recipe}", overrides=args.overrides)
    try:
        detail = f"every training image must have {required_image_channels(cfg)}"
        channels = Finding("image_channels", "PASS", f"{detail} channel(s)")
    except ValueError as exc:
        channels = Finding("image_channels", "FAIL", str(exc))
    findings = [channels, *check_recipe_model(cfg)]
    for finding in findings:
        print(f"{finding.status} {finding.name}: {finding.detail}")
    return int(any(finding.status == "FAIL" for finding in findings))


if __name__ == "__main__":
    raise SystemExit(main())
