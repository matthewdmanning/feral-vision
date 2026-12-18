# Environment setup

How a Claude Code session for this repository gets its tools, MCP servers,
plugins, and Git hooks. Read this when a session is missing a tool, an MCP
server fails to connect, or a plugin or hook behaves unexpectedly.

## Layers

| Layer | Where it lives | Who changes it | Applies to |
| --- | --- | --- | --- |
| Cloud environment: network, setup script | claude.ai, Settings → Environments → `feral-vision` | The owner, or an agent running on that environment | Cloud sessions on `feral-vision` |
| Local settings: plugins off, codegraph off | `.claude/settings.local.json`, written by the setup script, Git-ignored | The setup script | Sessions on that machine |
| Project settings: hooks, MCP denylist | [`.claude/settings.json`](../../.claude/settings.json) | A commit | Every session, local and cloud |
| Project MCP servers | [`.mcp.json`](../../.mcp.json) | A commit | Every session, unless denied |
| Git hooks | [`.githooks/`](../../.githooks/) plus `git config core.hooksPath .githooks` | A commit, then the config per clone | Every Git commit and push in that clone |
| Account connectors and plugins | claude.ai connectors and plugin settings | The owner | Every session on the account |

Settings precedence and merge rules: [Claude Code settings reference][settings].

## Cloud environment `feral-vision`

- Scope: personal. Saved for `matthewdmanning/feral-vision`.
- Network: unrestricted.
- Google Cloud: a service-account network secret lets the agent proxy sign
  Google API requests; the key never enters the session. The environment
  variable `PROJECT_ID` names the project, so the ID stays out of the
  repository. See [Google Cloud access from code](cloudops.md#google-cloud-access-from-code).
- Pick it in the environment menu when starting a cloud session. The Default
  environment serves every repository; keep repository-specific setup off it.

### Setup script

It runs as root when a session's container is built fresh, after the clone and
before Claude starts. It starts in the folder that holds the checkouts.
A resumed container does not rerun it.

~~~bash
#!/bin/bash
set -euo pipefail
# gitleaks: required by the .githooks pre-commit hook.
if ! command -v gitleaks >/dev/null 2>&1; then
  GOBIN=/usr/local/bin /usr/local/go/bin/go install github.com/zricethezav/gitleaks/v8@v8.21.2
fi
if [ -d feral-vision ]; then
  cd feral-vision
  # Build .venv now so the model-inspector MCP server starts within its timeout.
  uv sync --frozen
  git config core.hooksPath .githooks
  # Local settings for this environment only; Claude reads them at startup.
  # Turn off synced plugins this repo never uses, and skip the CodeGraph MCP
  # server when it is not installed (its index is local-only).
  python3 - <<'PY'
import json, shutil
s = {"enabledPlugins": {f"{n}@synced": False for n in (
    "design", "productivity", "cowork-plugin-management", "claude-tag-troubleshoot")}}
if not shutil.which("codegraph"):
    s["disabledMcpjsonServers"] = ["codegraph"]
with open(".claude/settings.local.json", "w") as f:
    json.dump(s, f, indent=2)
    f.write("\n")
PY
fi
~~~

The stored copy in Settings is authoritative. Update this block when it changes.

Why each step exists:

| Step | Without it |
| --- | --- |
| `go install gitleaks` | `.githooks/pre-commit` exits 1 on every commit. |
| `uv sync --frozen` | `model-inspector` syncs the full venv on first launch and misses the 30 s MCP connect timeout. With a ready venv it connects in under 1 s; its first tool call takes 2–4 s while PyTorch loads, and later calls take milliseconds (measured in a cloud session, 2026-12-18). |
| `git config core.hooksPath .githooks` | No Git hook runs; bad commit messages and unformatted files reach the remote. |
| `enabledPlugins … false` | Four unused plugins load, and two of them bring nine MCP servers that never authenticate. |
| `disabledMcpjsonServers: ["codegraph"]` | `codegraph` fails to start: the binary is not installed and `.codegraph/` holds no index in a fresh clone. |

Docs: [Claude Code on the web][web] (environments, setup scripts, network).

## MCP servers

| Server | Source | State in a `feral-vision` cloud session |
| --- | --- | --- |
| `model-inspector` | `.mcp.json`: `uv run --frozen python mcp/server/main.py` | On. Needs the synced venv. |
| `codegraph` | `.mcp.json`: `codegraph serve --mcp` | Off unless `codegraph` is on `PATH`. On for local clones with an index. |
| Context7, memory, claude-code-remote | Account and platform | On. |
| claude-artifacts, Claude Docs | Account and platform | Denied by `deniedMcpServers` (`serverName`). |
| Gmail, Google Calendar, Google Drive, Docs, Sheets, Indeed | claude.ai connectors | Denied by `deniedMcpServers` (`serverName`). |
| Slack, Figma, Linear, Asana, Atlassian, Notion, Intercom, monday, ClickUp | design and productivity plugins | Denied by `deniedMcpServers` (`serverUrl`), and their plugins are off. |

`deniedMcpServers` in the committed `.claude/settings.json` applies everywhere,
including local sessions. A connector's `serverName` is the name the session
shows, with underscores: `Google_Calendar`, not `Google Calendar`.

`model-inspector` runs in the full project venv, including the GPU build of
PyTorch (about 3.4 GB of the 6.2 GB venv), though it never uses a GPU. It
needs PyTorch for the Ultralytics and TorchVision sources. A separate
CPU-only venv for the server would save nothing: the Git hooks, the Ruff edit
hook and the tests still sync the full venv. A CPU-only project venv in cloud
sessions fails too: `uv run` matches the venv to `uv.lock` before each command
and would reinstall the GPU build. Decided 2026-12-18.

Docs: [MCP][mcp], [MCP allowlists and denylists][managed-mcp],
[`deniedMcpServers`, `disabledMcpjsonServers`][settings].

## Plugins

Plugins enabled on claude.ai sync into `~/.claude/plugins/synced/` and load as
`<name>@synced`. Turn one off with `"<name>@synced": false` in `enabledPlugins`.
A plugin the organization marks as required cannot be turned off this way.

| Where the key is set | Effect |
| --- | --- |
| `.claude/settings.local.json` (setup script) | This environment only. Current choice. |
| `.claude/settings.json` (committed) | Every environment and every local clone. |
| User settings, or claude.ai plugin settings | Every project on the account. |
| `"syncClaudeAiPlugins": false` | Stops all synced plugins. |

Plugins load at startup. A change takes effect in the next session; the setup
script needs no reload step.

Docs: [Plugin loading and synced plugins][plugins].

## Hooks

Three systems share one rule set in [`.githooks/`](../../.githooks/):

| Trigger | File | Checks |
| --- | --- | --- |
| Git `pre-commit` | `.githooks/pre-commit` | gitleaks on staged changes; protected files (`protected_paths.py staged`); `uv lock --check` when `pyproject.toml` or `uv.lock` is staged; Ruff check and format on staged Python files. |
| Git `commit-msg` | `.githooks/commit-msg` | `cz check` Conventional Commit message. |
| Git `pre-push` | `.githooks/pre-push` | `cz check --rev-range` and Ruff over everything since `origin/main` (`PUSH_BASE` overrides). |
| Claude `PreToolUse` on `Edit\|Write\|NotebookEdit\|Bash` | `.githooks/protected_paths.py claude` | Denies edits to `.env*`, Terraform state, `*.tfvars`, `uv.lock`; denies `--no-verify`, `git commit -n`, and `core.hooksPath` changes. |
| Claude `PostToolUse` on `Edit\|Write` | `.githooks/ruff_edit.py` | Ruff format and `check --fix` on the edited Python file; leftover errors go back to Claude (exit 2). |
| Antigravity `PreToolUse` on `read_file\|edit_file\|write_file\|run_command` | `.githooks/protected_paths.py antigravity` | Denies reads of `.env.local`, `.venv/**`, `__pycache__`, `*.pyc`, `*.pyo`; denies writes to those plus `.env*`, Terraform state, `*.tfvars`, `uv.lock`; denies `--no-verify`, `git commit -n`, and `core.hooksPath` changes. |
| Antigravity `PostToolUse` on `edit_file\|write_file` | `.githooks/ruff_edit.py` | Ruff format and `check --fix` on the edited Python file; unfixed errors return via `overwriteResult`. |
| Antigravity `Stop` | `.githooks/session_log.py` | Appends a turn summary to `.claude/session_log.jsonl`. |

## Antigravity / Gemini workspace setup

Repository-scoped configuration for Antigravity (`agy`) and Gemini CLI mirrors
the Claude Code setup without duplicating global personal config:

| Concern | Where it lives | Notes |
| --- | --- | --- |
| Custom agents & subagents | [`.agents/agents/`](../../.agents/agents/) | `google-cloud-engineer`, `terraform-engineer`, `maestro`, and `feedback-doc-summarizer`, referencing canonical `.claude/agents/` domain docs and `.agents/skills/`. |
| Workspace MCP servers | [`.agents/mcp_config.json`](../../.agents/mcp_config.json), [`.gemini/settings.json`](../../.gemini/settings.json) | `codegraph` (eager `codegraph_explore`), `model-inspector`, and `context7` (`https://mcp.context7.com/mcp`). |
| Lifecycle hooks & path guards | [`.agents/hooks.json`](../../.agents/hooks.json) | Enforces `.githooks/` protected paths, `.venv`/cache/secret read-write denials, Ruff auto-fix, and session logging. |
| Skill availability | [`.agents/skills.json`](../../.agents/skills.json), [`.gemini/skills/`](../../.gemini/skills/) | Excludes the 18 unused Terraform-provider/Packer skills (`"off"` in `.claude/settings.json`); `.gemini/skills/` symlinks match `.agents/skills/`. |
| Repository rules | [`GEMINI.md`](../../GEMINI.md) | CodeGraph guidance plus pointer to [`project_instructions.md`](project_instructions.md). |

Do not skip a hook. Fix what it reports. `pre-push` fails if `origin/main` is
not fetched: run `git fetch origin main`.

Docs: [Claude Code hooks][hooks], [`cz check`][cz-check], [`uv lock --check`][uv-lock],
[gitleaks][gitleaks].

## Commands

Check the session:

~~~bash
claude plugin list                    # synced plugins and their loaded/disabled status
claude mcp list                       # .mcp.json servers only; connectors are not listed
cat .claude/settings.local.json       # what the setup script wrote
git config core.hooksPath             # expect .githooks
command -v gitleaks uv codegraph      # tools the hooks and servers need
uv lock --check                       # lock file matches pyproject.toml
~~~

Rerun the setup steps by hand, from the folder that holds the checkout, when a
container was resumed rather than rebuilt, or after changing the script:

~~~bash
# Save the script above as /tmp/setup.sh, then:
cd "$(git rev-parse --show-toplevel)/.." && bash /tmp/setup.sh
~~~

Local clone (not a cloud session):

~~~bash
uv sync
git config core.hooksPath .githooks   # once per clone; needs gitleaks on PATH
~~~

## Changing the setup

| Change | How |
| --- | --- |
| Setup script, network | Settings → Environments → `feral-vision`. An agent can do it with `update_environment` only from a session running on `feral-vision`; each change asks the owner to approve. |
| Hooks, MCP denylist | Edit `.claude/settings.json` or `.githooks/`, commit, push. |
| Project MCP servers | Edit `.mcp.json`, commit, push. |
| Connectors, plugins for every project | claude.ai connector and plugin settings. |

After a change, update this document in the same commit.

[web]: https://code.claude.com/docs/en/claude-code-on-the-web
[settings]: https://code.claude.com/docs/en/settings-reference
[mcp]: https://code.claude.com/docs/en/mcp
[managed-mcp]: https://code.claude.com/docs/en/managed-mcp
[plugins]: https://code.claude.com/docs/en/plugins/loading
[hooks]: https://code.claude.com/docs/en/hooks
[cz-check]: https://commitizen-tools.github.io/commitizen/commands/check/
[uv-lock]: https://docs.astral.sh/uv/reference/cli/#uv-lock
[gitleaks]: https://github.com/gitleaks/gitleaks
