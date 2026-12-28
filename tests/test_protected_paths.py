"""Shell commands and paths blocked or allowed by PreToolUse hooks."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "protected_paths.py"
_spec = importlib.util.spec_from_file_location("protected_paths", HOOK)
assert _spec is not None
assert _spec.loader is not None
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


def _run_antigravity_hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tool_name: str,
    args: dict[str, str],
) -> dict[str, object]:
    """Invoke check_antigravity with a mocked stdin payload and parse stdout."""
    payload = {"toolCall": {"id": "toolu_1", "name": tool_name, "args": args}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    rc = protected_paths.check_antigravity()
    assert rc == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    "path",
    [
        ".env.local",
        "C:\\GitHub\\feral-vision\\.env.local",
        ".venv/Lib/site-packages/mod.py",
        "src/__pycache__/mod.cpython-312.pyc",
        "foo/bar.pyo",
    ],
)
def test_antigravity_denies_protected_reads(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    path: str,
) -> None:
    result = _run_antigravity_hook(monkeypatch, capsys, "read_file", {"Path": path})
    assert result["decision"] == "deny"


@pytest.mark.parametrize(
    "path",
    [
        ".env.example",
        "src/sightkit_learn/__init__.py",
    ],
)
def test_antigravity_allows_safe_reads(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    path: str,
) -> None:
    result = _run_antigravity_hook(monkeypatch, capsys, "read_file", {"Path": path})
    assert result == {}


@pytest.mark.parametrize(
    "path",
    [
        "uv.lock",
        ".env",
        "feral-vision/terraform/runs/training_vm/terraform.tfstate",
        "feral-vision/terraform/runs/training_vm/run.tfvars",
        ".venv/pyvenv.cfg",
        "src/__pycache__/a.pyc",
        "docs/_build/index.html",
    ],
)
def test_antigravity_denies_protected_writes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    path: str,
) -> None:
    result = _run_antigravity_hook(monkeypatch, capsys, "edit_file", {"Path": path})
    assert result["decision"] == "deny"


def test_antigravity_denies_no_verify_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = _run_antigravity_hook(
        monkeypatch,
        capsys,
        "run_command",
        {"CommandLine": "git commit --no-verify -m test"},
    )
    assert result["decision"] == "deny"
    assert "Do not skip Git hooks" in str(result["reason"])
