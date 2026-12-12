"""Claude Code SessionEnd hook: log one summary line per session.

Writes one JSON file per session to the private ``agents`` repo (fallback:
``.claude/session_log.jsonl``) with the session id, end
reason, branch, and counts parsed from the transcript (tool calls, tool errors,
skills invoked). The weekly ``reflect`` task reads this file to find ways to
improve the agent and its workflow.

Never blocks: any failure exits 0. Standard library only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

LOG = Path(".claude/session_log.jsonl")


def scan(transcript: Path) -> dict[str, object]:
    """Count tool calls, tool errors, and skills in a transcript JSONL file."""
    tools: Counter[str] = Counter()
    skills: Counter[str] = Counter()
    errors = 0
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            content = (json.loads(line).get("message") or {}).get("content")
        except (json.JSONDecodeError, AttributeError):
            continue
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


LOG_REPO_URL = "https://github.com/matthewdmanning/agents"
LOG_REPO_DIR = Path(os.environ.get("AGENT_LOG_REPO", "~/agents")).expanduser()


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run git in ``repo`` without ever raising on a non-zero exit."""
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def publish(entry: dict[str, object]) -> bool:
    """Write the entry to the private log repo and push it to its main branch.

    One file per session avoids merge conflicts between parallel sessions.
    Returns False when the repo is unavailable, so the caller can fall back.
    """
    repo = LOG_REPO_DIR
    if not (repo / ".git").is_dir():
        clone = subprocess.run(
            ["git", "clone", "-q", "--depth", "1", LOG_REPO_URL, str(repo)],
            capture_output=True,
            check=False,
            timeout=120,
        )
        if clone.returncode:
            return False
    path = repo / "session-logs" / "feral-vision" / f"{entry['session_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    git(repo, "add", str(path))
    if git(
        repo, "commit", "-q", "-m", "chore(logs): add feral-vision session"
    ).returncode:
        return False
    for _ in range(3):
        git(repo, "pull", "-q", "--rebase", "origin", "main")
        if git(repo, "push", "-q", "origin", "HEAD:main").returncode == 0:
            return True
    return False


def main() -> int:
    event = json.load(sys.stdin)
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ".")
    entry: dict[str, object] = {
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
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - a logging hook must never block a session
        sys.exit(0)
