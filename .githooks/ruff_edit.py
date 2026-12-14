"""Claude Code PostToolUse hook: format and lint the Python file just edited.

Runs the same Ruff version and settings as ``.githooks/pre-commit``, so a file
that passes here also passes at commit time. Remaining lint errors are sent to
Claude on stderr with exit code 2, so it fixes them before moving on.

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


def main() -> int:
    event = json.load(sys.stdin)
    file_path = (event.get("tool_input") or {}).get("file_path") or ""
    if not file_path.endswith((".py", ".pyi")):
        return 0

    root = Path(
        os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or "."
    ).resolve()
    path = Path(file_path).resolve()
    if not path.is_file() or not path.is_relative_to(root):
        return 0

    target = str(path.relative_to(root))
    ruff("format", "--force-exclude", "--quiet", target, cwd=root)
    # F401 waits for pre-commit: an import often comes one edit before its use.
    result = ruff(
        "check",
        "--fix",
        "--ignore",
        "F401",
        "--force-exclude",
        "--quiet",
        target,
        cwd=root,
    )
    if result.returncode == 0:
        return 0

    print(f"Ruff found problems in {target} it could not fix:", file=sys.stderr)
    print((result.stdout + result.stderr).strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
