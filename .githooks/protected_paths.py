"""Block changes to protected files, for Git, Claude Code, and Antigravity hooks.

One rule set serves all callers:

    python3 -I .githooks/protected_paths.py staged       # Git pre-commit
    python3 -I .githooks/protected_paths.py claude       # Claude Code PreToolUse
    python3 -I .githooks/protected_paths.py antigravity  # Antigravity PreToolUse

Standard library only, so it runs before ``uv sync``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import PurePosixPath

# Hand edits to these files are never right; regenerate them instead.
GENERATED = {
    "uv.lock": "Regenerate it with `uv lock` or `uv add`; never edit it by hand.",
}

# Patterns for files that hold secrets or live state. Never commit or edit them.
PROTECTED_PATTERNS = (
    (re.compile(r"(^|/)\.env(\..+)?$"), "Environment files hold secrets."),
    (re.compile(r"\.tfstate(\..+)?$"), "Terraform state is managed by Terraform."),
    (re.compile(r"\.tfvars(\.json)?$"), "Terraform variable files hold cloud values."),
)
PROTECTED_ALLOWED = re.compile(r"(^|/)\.env\.(example|sample|template)$")

# Workspace paths excluded from Antigravity read/write tools (matches Claude permissions.deny).
WORKSPACE_DENY_PATTERNS = (
    (re.compile(r"(^|/)\.venv(/|$)"), "Virtual environments are managed by `uv sync`."),
    (re.compile(r"(^|/)__pycache__(/|$)"), "Python bytecode caches are generated."),
    (re.compile(r"\.(pyc|pyo)$"), "Compiled Python files are generated."),
)
READ_DENY_PATTERNS = (
    (re.compile(r"(^|/)\.env\.local$"), "Local environment files hold secrets."),
    *WORKSPACE_DENY_PATTERNS,
)

# Skipping or rewiring Git hooks bypasses the gitleaks, Ruff, and commit gates.
# Each pattern stays inside one command: a git call at the start of a segment,
# up to the next ; & | or newline.
_GIT = r"(?:^|[;&|(\n])\s*git\s[^;&|\n]*"
NO_VERIFY = re.compile(_GIT + r"\s--no-verify\b")
COMMIT_N = re.compile(_GIT + r"\bcommit\b[^;&|\n]*\s-[a-zA-Z]*n[a-zA-Z]*\b")
HOOKS_PATH = re.compile(_GIT + r"\bconfig\b[^;&|\n]*\bcore\.hooksPath\b")
# Options and subcommands that change the setting; anything else only reads it.
CONFIG_WRITE = re.compile(r"\s(?:--unset(?:-all)?|--replace-all|--add|unset|set)\b")
REDIRECT = re.compile(r"\d?>>?&?\s*\S+")


def sets_hooks_path(command: str) -> bool:
    """Return True if ``command`` sets or unsets ``core.hooksPath``.

    A read (``--get``, ``get``, ``--list``, or the bare name) is allowed.
    """
    for match in HOOKS_PATH.finditer(command):
        value = re.match(r"[^;&|\n)]*", command[match.end() :]).group(0)
        if CONFIG_WRITE.search(match.group(0)) or REDIRECT.sub("", value).strip():
            return True
    return False


def protected_reason(path: str) -> str | None:
    """Return why ``path`` must not be committed or edited, else None."""
    posix = path.replace("\\", "/")
    if PROTECTED_ALLOWED.search(posix):
        return None
    for pattern, reason in PROTECTED_PATTERNS:
        if pattern.search(posix):
            return reason
    return None


def edit_reason(path: str) -> str | None:
    """Return why an agent must not edit ``path`` directly, else None."""
    name = PurePosixPath(path.replace("\\", "/")).name
    if name in GENERATED:
        return GENERATED[name]
    return protected_reason(path)


def bash_reason(command: str) -> str | None:
    """Return why a shell command that skips or rewires Git hooks is blocked."""
    if NO_VERIFY.search(command):
        return "Do not skip Git hooks with --no-verify. Fix what the hook reports."
    if COMMIT_N.search(command):
        return "Do not skip Git hooks with `git commit -n`. Fix what the hook reports."
    if sets_hooks_path(command) and ".githooks" not in command:
        return "core.hooksPath must stay `.githooks`."
    return None


def check_staged() -> int:
    """Git pre-commit mode: fail if a protected file is staged."""
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    blocked = [(p, r) for p in out.split("\0") if p and (r := protected_reason(p))]
    for path, reason in blocked:
        print(f"pre-commit: {path} is protected. {reason}", file=sys.stderr)
    if blocked:
        print(
            "pre-commit: unstage it with `git restore --staged <path>`.",
            file=sys.stderr,
        )
    return 1 if blocked else 0


def _match_patterns(
    path: str, patterns: tuple[tuple[re.Pattern[str], str], ...]
) -> str | None:
    """Return the first matching denial reason for ``path``, else None."""
    posix = path.replace("\\", "/")
    for pattern, reason in patterns:
        if pattern.search(posix):
            return reason
    return None


def read_deny_reason(path: str) -> str | None:
    """Return why an agent must not read ``path``, else None."""
    return _match_patterns(path, READ_DENY_PATTERNS)


def write_deny_reason(path: str) -> str | None:
    """Return why an agent must not edit or write ``path``, else None."""
    return edit_reason(path) or _match_patterns(path, WORKSPACE_DENY_PATTERNS)


def check_claude() -> int:
    """Claude Code PreToolUse mode: print a deny decision for a blocked call."""
    event = json.load(sys.stdin)
    tool_input = event.get("tool_input") or {}
    if event.get("tool_name") == "Bash":
        reason = bash_reason(tool_input.get("command", ""))
    else:
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        reason = edit_reason(path) if path else None
        if reason:
            reason = f"{PurePosixPath(path.replace(chr(92), '/')).name} is protected. {reason}"
    if reason:
        decision = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
        print(json.dumps({"hookSpecificOutput": decision}))
    return 0


def check_antigravity() -> int:
    """Antigravity PreToolUse mode: emit protojson allow or deny decision."""
    event = json.load(sys.stdin)
    tool_call = event.get("toolCall") or {}
    tool_name = tool_call.get("name") or ""
    args = tool_call.get("args") or {}
    reason: str | None = None

    if tool_name == "run_command":
        command = args.get("CommandLine") or args.get("command") or ""
        reason = bash_reason(command)
    elif tool_name == "read_file":
        path = args.get("Path") or args.get("path") or args.get("file_path") or ""
        if path:
            reason = read_deny_reason(path)
            if reason:
                name = PurePosixPath(path.replace("\\", "/")).name
                reason = f"{name} is protected. {reason}"
    elif tool_name in ("edit_file", "write_file"):
        path = (
            args.get("Path")
            or args.get("path")
            or args.get("file_path")
            or args.get("TargetFile")
            or ""
        )
        if path:
            reason = write_deny_reason(path)
            if reason:
                name = PurePosixPath(path.replace("\\", "/")).name
                reason = f"{name} is protected. {reason}"

    if reason:
        print(json.dumps({"decision": "deny", "reason": reason}))
    else:
        print("{}")
    return 0


def main(argv: list[str]) -> int:
    modes = {
        "staged": check_staged,
        "claude": check_claude,
        "antigravity": check_antigravity,
    }
    if len(argv) != 2 or argv[1] not in modes:
        print("usage: protected_paths.py staged|claude|antigravity", file=sys.stderr)
        return 2
    return modes[argv[1]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
