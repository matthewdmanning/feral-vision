"""Shell commands that the Claude Code PreToolUse hook blocks or allows."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "protected_paths.py"
_spec = importlib.util.spec_from_file_location("protected_paths", HOOK)
assert _spec and _spec.loader
protected_paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(protected_paths)


@pytest.mark.parametrize(
    "command",
    [
        "git config core.hooksPath",
        "git config --get core.hooksPath",
        "git config get core.hooksPath",
        "git config --local --get core.hooksPath 2>/dev/null",
        "git config core.hooksPath || echo unset",
        "git config core.hooksPath .githooks",
    ],
)
def test_allows_reads_and_the_project_hooks_path(command: str) -> None:
    assert protected_paths.bash_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "git config core.hooksPath /tmp/hooks",
        "git config core.hooksPath ''",
        "git config --unset core.hooksPath",
        "git config unset core.hooksPath",
        "git config set core.hooksPath other",
        "git -c x=y config --global core.hooksPath other > /dev/null",
        "git config --get core.hooksPath; git config --unset core.hooksPath",
    ],
)
def test_blocks_changes_to_hooks_path(command: str) -> None:
    assert (
        protected_paths.bash_reason(command) == "core.hooksPath must stay `.githooks`."
    )


@pytest.mark.parametrize("command", ["git commit --no-verify -m x", "git commit -nm x"])
def test_blocks_skipped_hooks(command: str) -> None:
    assert "Do not skip Git hooks" in protected_paths.bash_reason(command)
