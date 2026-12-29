# Session: gemini-setup-ci-linters
Date: 2026-12-27

## Commands Run
- `/agy-customizations` → audited Gemini/Antigravity config against Claude Code (repo and global)
- `/onboard-agent` → read `.maestro.md`, verified 8 JSON configs, repo/global hooks, MCP targets, skill excludes, and agents
- `/capture` → wrote this session summary and appended decision entry

## Decisions
- Mirrored Claude global instructions (`CLAUDE.md`) and all 3 global rules (`ci-review`, `context7`, `secrets`) directly into `~/.gemini/GEMINI.md` (8,036 bytes, under 24 KB limit) so both Antigravity and Gemini CLI always load them.
- Translated Claude global hooks (`block-forced-branch-deletion.ps1`, `preflight.ps1`) to Antigravity's protojson contract under `~/.gemini/config/scripts/` and registered them in `~/.gemini/config/hooks.json`.
- Followed the repo skill layout for the 4 active global skills (`decision-rule`, `git-workflow`, `safe-worktree-cleanup`, `technical-documentation`): canonical files in `.agents/skills/`, mode-`120000` relative symlinks in `.claude/skills/` and `.gemini/skills/`.
- Removed duplicate `push: branches-ignore: [main]` triggers from `.github/workflows/dev.yml` (now `workflow_dispatch`) and `.github/workflows/codeql.yml` (kept `pull_request: [main]` + weekly `schedule`, added `cancel-in-progress: true` concurrency) to cut 4 duplicate runner jobs per PR push.
- Enabled Ruff `D` (`numpy`), `BLE001`, `S110`, `S112`, and `PT` in `pyproject.toml`, and exempted `tests/**` from `D` docstring rules in both `pyproject.toml` and `docs/agents/coding-standards.md` (166 of 172 `D103` hits were in `tests/`).
- Allowed `src/templates/terraform/tests/` alongside `feral-vision/terraform/tests/` in `tests/test_project_rules.py`.
- Used a folder-level `.agents/skills/.markdownlint.json` extending `../../.markdownlint.json` (disabling `MD041`, `MD025`, `MD048`) after root `.markdownlint-cli2.jsonc` `overrides.filter` failed to match dot-prefixed `.agents/`.

## Files Changed

### Global (`~/.gemini/`)
- `~/.gemini/GEMINI.md` — merged Claude instructions, rules, `CodeGraph`, and `Git Branching`
- `~/.gemini/config/hooks.json` — added `PreToolUse` and `SessionStart` hooks
- `~/.gemini/config/scripts/block-forced-branch-deletion.ps1` — Antigravity `PreToolUse` hook
- `~/.gemini/config/scripts/preflight.ps1` — Antigravity `SessionStart` hook
- `~/.gemini/skills/` — copied `decision-rule`, `git-workflow`, and `safe-worktree-cleanup`

### PR #106 (`chore/add-global-skills`, commit `e827844`)
- `.agents/skills/{decision-rule,git-workflow,safe-worktree-cleanup,technical-documentation}/` — added 11 skill files
- `.claude/skills/{decision-rule,git-workflow,safe-worktree-cleanup,technical-documentation}` — added 4 relative symlinks
- `.gemini/skills/{decision-rule,git-workflow,safe-worktree-cleanup,technical-documentation}` — added 4 relative symlinks

### PR #107 (`chore/deduplicate-pr-ci`, commit `6f116c6`)
- `.github/workflows/dev.yml` — switched to `workflow_dispatch`
- `.github/workflows/codeql.yml` — removed `push` trigger, added concurrency group
- `pyproject.toml` — added `[tool.ruff.lint]`, `[tool.ruff.lint.pydocstyle]`, `[tool.ruff.lint.per-file-ignores]`
- `docs/agents/coding-standards.md` — exempted `tests/` from docstring requirements
- `.githooks/protected_paths.py` — blocked `docs/_build/` and added docstring on `main()`
- `tests/test_protected_paths.py` — added `docs/_build/index.html` test and split `PT018` assertion
- `tests/test_project_rules.py` — new contract test for `src/sightkit_learn/` import boundary and `*.tftest.hcl` directory boundary
- `.agents/skills/.markdownlint.json` — folder-level override for `SKILL.md`
- `.agents/skills/agent-workflow/SKILL.md` — fixed `MD029` ordered-list numbering (`2.`→`3.`, `3.`→`4.`)

## Open Issues
- 93 pre-existing Ruff violations remain across `src/` and `tests/` (`D101`: 24, `PT006`: 15, `D102`: 12, `PT018`: 9, `BLE001`: 7, `D103`: 6, `D100`: 5, `D104`: 4, `PT011`: 4, `D301`: 3, `D400`/`D401`/`D406`/`D407`: 1 each).
- Standalone `gemini` CLI is not on `PATH`; `agy.exe` is installed.
- No golden test cases exist yet for agent behavior (noted in `.maestro.md`).
- `markdownlint-cli2` is installed globally (`v0.25.0`), not yet wired into CI or pre-commit.

## Next Steps
1. Merge PR #106 and PR #107 after CI passes, then pull `origin/main` and clean up merged branches with `safe-worktree-cleanup`.
2. Decide whether to burn down the 93 existing Ruff violations in `src/`/`tests/` or scope CI to changed files only (already done in `quality.yml`).
3. Run `/diagnose` for a baseline Maestro workflow health check (per `/onboard-agent`).
4. Optionally wire `markdownlint-cli2` into CI for `docs/` and `.agents/skills/`.
