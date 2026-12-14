"""Claude Code SessionEnd and Antigravity Stop hook: log one summary line.

POSTs one JSON entry per completed session/turn to the private log endpoint
(fallback: ``.claude/session_log.jsonl``, gitignored) with the session id, end
reason, branch, and counts parsed from the transcript (tool calls, tool errors,
skills invoked). The weekly ``reflect`` task reads this file to find ways to
improve the agent and its workflow.

Never blocks: any failure exits 0. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

LOG = Path(".claude/session_log.jsonl")
_AGY_SKILL_PATH_RE = re.compile(r"skills[\\/]([^\\/]+)[\\/]SKILL\.md")


def scan(transcript: Path) -> dict[str, object]:
    """Count tool calls, tool errors, and skills in Claude or Antigravity JSONL."""
    tools: Counter[str] = Counter()
    skills: Counter[str] = Counter()
    errors = 0
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue

        # Antigravity transcript entries store tool calls on PLANNER_RESPONSE rows
        # and execution errors/exit codes on GENERIC rows.
        if "tool_calls" in row or "step_index" in row:
            tool_calls = row.get("tool_calls")
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    if not isinstance(call, dict):
                        continue
                    name = str(call.get("name"))
                    tools[name] += 1
                    if name == "read_file":
                        args = call.get("args") or {}
                        if isinstance(args, dict):
                            path_val = str(args.get("Path") or "")
                            match = _AGY_SKILL_PATH_RE.search(path_val)
                            if match:
                                skills[match.group(1)] += 1
            if row.get("type") == "USER_INPUT":
                content_text = row.get("content")
                if isinstance(content_text, str) and "<SKILL>" in content_text:
                    for skill_name in _AGY_SKILL_PATH_RE.findall(content_text):
                        skills[skill_name] += 1
            exit_code = row.get("exit_code")
            if row.get("status") == "ERROR" or (
                isinstance(exit_code, int) and exit_code != 0
            ):
                errors += 1
            continue

        content = (row.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                tools[str(block.get("name"))] += 1
                if block.get("name") == "Skill":
                    skills[str((block.get("input") or {}).get("skill"))] += 1
            elif block.get("type") == "tool_result" and block.get("is_error"):
                errors += 1

    return {
        "tool_calls": sum(tools.values()),
        "tool_errors": errors,
        "top_tools": dict(tools.most_common(5)),
        "skills": dict(skills),
    }


def branch(root: Path) -> str:
    """Return the current git branch, or an empty string."""
    result = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def publish(entry: dict[str, object]) -> bool:
    """POST the entry to the private log endpoint.

    ``AGENT_LOG_URL`` is the function URL. In cloud sessions the network proxy
    replaces the ``X-Log-Key`` header with the saved network secret, so the
    placeholder is enough; local sessions set ``AGENT_LOG_KEY``.
    Returns False on any failure so the caller can fall back to the local log.
    """
    url = os.environ.get("AGENT_LOG_URL")
    if not url:
        return False
    request = urllib.request.Request(  # noqa: S310 - URL comes from our own env
        url,
        data=json.dumps(entry).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Log-Key": os.environ.get("AGENT_LOG_KEY", "proxy-replaces-this"),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310
            return 200 <= response.status < 300
    except (OSError, ValueError):
        return False


def main() -> int:
    """Parse a Claude SessionEnd or Antigravity Stop hook event and log summary."""
    event = json.load(sys.stdin)
    is_antigravity = any(
        key in event
        for key in ("conversationId", "transcriptPath", "terminationReason")
    )

    if is_antigravity:
        workspaces = event.get("workspacePaths")
        ws_root = workspaces[0] if isinstance(workspaces, list) and workspaces else None
        root = Path(event.get("cwd") or ws_root or ".")
        entry: dict[str, object] = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "client": "antigravity",
            "session_id": event.get("conversationId"),
            "reason": event.get("terminationReason"),
            "branch": branch(root),
            "cloud": False,
        }
        transcript = Path(event.get("transcriptPath") or "")
    else:
        root = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ".")
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "session_id": event.get("session_id"),
            "reason": event.get("reason"),
            "branch": branch(root),
            "cloud": bool(os.environ.get("CLAUDE_CODE_REMOTE")),
        }
        transcript = Path(event.get("transcript_path") or "")

    if transcript.is_file():
        entry.update(scan(transcript))
    if not publish(entry):
        log = root / LOG
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    if is_antigravity:
        print("{}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - a logging hook must never block a session
        sys.exit(0)
