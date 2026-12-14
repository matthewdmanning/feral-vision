"""Resolve the PROJECT_NAME display name to a Google Cloud project ID.

PROJECT_NAME comes from the environment (load_training_parameters) or, if
unset there, from --env-file. The display name and the project ID never reach
standard output unless the caller asks for shell ``export`` lines, which are
meant for ``eval``:

    eval "$(uv run --frozen python feral-vision/scripts/resolve_project_id.py --export)"

That sets PROJECT_ID and CLOUDSDK_CORE_PROJECT.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from sightkit_learn.google_cloud import find_project_id


def read_project_name(env_path: Path) -> str:
    """Return PROJECT_NAME from a dotenv file without printing it."""
    name = dotenv_values(env_path, interpolate=False).get("PROJECT_NAME")
    if not name:
        raise KeyError(f"PROJECT_NAME is missing or empty in {env_path}")
    return name


def mask(value: str, visible: int = 3) -> str:
    """Show only the first characters of a sensitive value."""
    return f"{value[:visible]}***"


def main(argv: list[str] | None = None) -> int:
    """Resolve the project ID and print it masked, or as a shell export."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", type=Path, default=Path(".env.local"))
    parser.add_argument(
        "--export",
        action="store_true",
        help="print PROJECT_ID and CLOUDSDK_CORE_PROJECT export lines for eval",
    )
    args = parser.parse_args(argv)

    name = os.environ.get("PROJECT_NAME") or read_project_name(args.env_file)
    project_id = find_project_id(name)
    print(f"Project resolved: {mask(project_id)}", file=sys.stderr)
    if args.export:
        print(f"export PROJECT_ID={project_id}")
        print(f"export CLOUDSDK_CORE_PROJECT={project_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
