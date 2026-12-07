# Handoff: Terraform agent

Date: 2026-12-06
Branch: `docs/agent-guidance-audit-20261028`
State: all changes are uncommitted.

## Goal

Move from one general agent to specialized agents. Each agent owns the docs
for its task. The Terraform agent is the first one. It has two tasks:

1. Create and edit Terraform files.
2. Debug a failed Terraform run.

## Result

| Path | Status | Content |
| --- | --- | --- |
| `.claude/agents/terraform-engineer.md` | New | Agent with the full procedure. Operations: Author, Debug, Destroy. |
| `.claude/agents/terraform-engineer/roots.md` | New | Reference for each root: scope, network, state, inputs, locks, bans. |
| `.claude/agents/terraform-engineer/debug.md` | New | Debug steps and the first-red-checkpoint table. |
| `docs/agents/terraform.md` | Deleted | Content moved to `roots.md` and the agent body. |
| `docs/agents/cloudops.md` | Edited | Link now points to `roots.md`. |
| `docs/agents/program-flow.md` | Edited | Link now points to `roots.md`. |
| `docs/agents/project_instructions.md` | Edited | Terraform routing row now names the agent. |

The deleted `terraform.md` had uncommitted edits by the user. Those edits
(local state backend, bucket inputs from `.env.local`) are in `roots.md`.

## Decisions made

- **Agent, not skill.** A `terraform-workflow` skill existed for part of the
  session. It was deleted. Reason: its description loaded into every session,
  and only the agent needs it.
- **Preloaded skills.** The agent frontmatter preloads `terraform-style-guide`
  and `terraform-test` through the `skills:` field.
- **`skillOverrides` stays as is.** The user tuned it. Do not change it.
- **Frontmatter of vendored skills stays as is.** `disable-model-invocation: true`
  blocks preload into a subagent.
- **Import is a stop.** `terraform-search-import` is `user-invocable-only`.
  It does live discovery and runs `apply`. The agent asks the user before any import.
- **Not used:** `terraform-policy` and `terraform-stacks`. The repository has
  no policy or Stacks files.
- **Operator-owned commands.** The agent writes `plan`, `apply`, `destroy`,
  `import`, `state`, `test`, and `preflight.py` as commands. The operator runs them.
- **Doc style.** The agent docs follow the `writing-for-agents` skill:
  steps with a "Done when" line, leading words, positive targets, hard bans
  only where no positive form exists.

## Open items

1. Run the agent once to test it. Good inputs: a recent preflight failure and
   a request to add one variable to `runs/detection`. Check that the report
   names both preloaded skills.
2. Decide whether `user-invocable-only` in `skillOverrides` blocks preload.
   The docs do not say. Item 1 answers this for `terraform-style-guide` and
   `terraform-test` only if they are later hidden.
3. Decide whether Codex and Gemini need their own Terraform agent. They lost
   the shared skill. They can read `roots.md` through the doc links.
4. Decide whether the same layout applies to the other `docs/agents/` files:
   agent body for steps, `<agent>/` folder for system and asset reference,
   a separate file for a branch only some runs need.
5. Commit the work. Load `git-workflow` and confirm the gitleaks hook first.

## Backups

Copies of all files before each change are in the session scratchpad:
`backup/` (before the doc move) and `backup2/` (before the skill removal).
The scratchpad can be cleared. Git has the committed versions.
