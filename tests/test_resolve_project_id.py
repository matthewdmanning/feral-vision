"""PROJECT_NAME reading and masked output for the project ID lookup."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.resolve_project_id import mask, read_project_name


def test_read_project_name_handles_quotes_and_export(tmp_path: Path) -> None:
    env = tmp_path / ".env.local"
    env.write_text('export PROJECT_NAME="my project"\nOTHER=x\n')

    assert read_project_name(env) == "my project"


def test_read_project_name_rejects_missing_key(tmp_path: Path) -> None:
    env = tmp_path / ".env.local"
    env.write_text("OTHER=x\n")

    with pytest.raises(KeyError, match="PROJECT_NAME"):
        read_project_name(env)


def test_mask_keeps_only_prefix() -> None:
    assert mask("project-12345") == "pro***"
