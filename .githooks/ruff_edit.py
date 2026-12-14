"""Claude Code and Antigravity PostToolUse hook: format and lint edited Python.

Runs the same Ruff version and settings as ``.githooks/pre-commit``, so a file
that passes here also passes at commit time. Remaining lint errors are sent to
Claude on stderr with exit code 2, or returned to Antigravity via
``overwriteResult`` on stdout with exit code 0.

Standard library only; Ruff itself runs through ``uv run --frozen``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def ruff(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run the locked Ruff with ``args`` from the project root."""
    return subprocess.run(
        ["uv", "run", "--frozen", "ruff", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _extract_event(event: dict[str, object]) -> tuple[bool, str, Path]:
    """Return ``(is_antigravity, file_path, project_root)`` from a hook event."""
    tool_call = event.get("toolCall")
    if isinstance(tool_call, dict):
        args = tool_call.get("args")
        args_map = args if isinstance(args, dict) else {}
        file_path = str(
            args_map.get("Path")
            or args_map.get("path")
            or args_map.get("file_path")
            or args_map.get("TargetFile")
            or ""
        )
        workspaces = event.get("workspacePaths")
        ws_root = workspaces[0] if isinstance(workspaces, list) and workspaces else None
        root_str = str(event.get("cwd") or ws_root or ".")
        return True, file_path, Path(root_str).resolve()

    tool_input = event.get("tool_input")
    input_map = tool_input if isinstance(tool_input, dict) else {}
    file_path = str(input_map.get("file_path") or "")
    root_str = str(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ".")
    return False, file_path, Path(root_str).resolve()


def main() -> int:
    """Format and lint the edited Python file for Claude Code or Antigravity."""
    event = json.load(sys.stdin)
    is_antigravity, file_path, root = _extract_event(event)
    if not file_path.endswith((".py", ".pyi")):
        if is_antigravity:
            print("{}")
        return 0

    path = Path(file_path).resolve()
    if not path.is_file() or not path.is_relative_to(root):
        if is_antigravity:
            print("{}")
        return 0

    target = str(path.relative_to(root))
    ruff("format", "--force-exclude", "--quiet", target, cwd=root)
    result = ruff("check", "--fix", "--force-exclude", "--quiet", target, cwd=root)
    if result.returncode == 0:
        if is_antigravity:
            print("{}")
        return 0

    details = (result.stdout + result.stderr).strip()
    if is_antigravity:
        msg = f"Ruff found problems in {target} it could not fix:\n{details}"
        print(json.dumps({"overwriteResult": msg}))
        return 0

    print(f"Ruff found problems in {target} it could not fix:", file=sys.stderr)
    print(details, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
