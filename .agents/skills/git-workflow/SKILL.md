---
name: git-workflow
description: Non-negotiable git workflow rules for branches, commits, issues, and PRs — main-branch hygiene, branch/issue naming, commit conventions, and safe worktree/branch cleanup. Use before any git operation — fetching, branching, committing, opening a PR, or deleting a branch/worktree.
---

## Main Branch

- Fetch `main` (`git fetch origin main`) on startup, and at least once daily
  thereafter, so local `main` doesn't drift stale relative to `origin/main`.
  Fetch `main` after every PR. Ask the user if they want to pull /
  fast-forward local main.
- Never commit directly to `main`. Always branch off freshly-fetched `main`
  before the first edit.

## Issues

- When a user mentions a significant bug or new feature, ask if they want
  to create a GitHub Issue and a branch.
- Recommend creating an Issue for any noticed bug or planned feature before
  starting implementation.
- Add implementation details in the descriptions section, not the title.
- Use the project's Issues template.
- Tech-debt/TODO items (see a project's TECH_DEBT.md if present) are tagged
  `chore` — as the GitHub Issue label, the commit type, and the PR label.

## Branches

- If there's an open Issue for the work, name the branch
  `issue-{number}-short-description` (e.g. `issue-42-camera-close-button`).
- If there's no Issue (small/exploratory work), use a type-prefixed name
  instead: `feat-*`, `fix-*`, `ui-*`, `chore-*`, etc. — pick the prefix that
  best describes the change.
- If work unrelated to the current branch/issue is needed, stop and ask
  whether to open a new branch and issue first.
- Never use `git add -A` or `git add .`. Stage explicit paths only, so
  scratch/unrelated files are never swept in.
- Delete the branch after the PR is merged. To clean up branches/worktrees
  whose remote is gone, use the `safe-worktree-cleanup` skill — it checks
  each worktree for uncommitted changes and skips the one the current shell
  is inside before removing anything. Never force-delete a branch
  (`git branch -D`) or force-remove a worktree (`git worktree remove
  --force`) — a `PreToolUse` hook blocks both outright.

## Commits

- Use Conventional Commits: `<type>[scope]: <description>`
- Allowed types: `feat`, `fix`, `chore`, `refactor`, `test`, `docs`, `ci`,
  `build`, `perf`
- Strongly prefer standard types; do not invent new ones.

## Format Gates

Many repos gate the push on a formatter. Treat a blocked push as work to
finish, never as an obstacle to route around.

- Check before you push, not after: run the repo's check script (e.g.
  `npm run format:check`) so the verdict costs nothing.
- A gate that rewrites files in place leaves a dirty tree when it blocks.
  Commit that result and push again — a pre-push hook cannot amend commits
  that are already being pushed.
- Never skip a hook. A `PreToolUse` hook denies the skip flag, the empty
  `core.hooksPath`, and the environment variables that disable hooks. Only
  the user may bypass a hook, by running the command themselves.
- If a hook fails for a reason unrelated to what it checks, fix the hook.
  That is a real bug in the hook, and it is a smaller change than it looks.
- Know what the gate covers. A prettier gate reads JavaScript, TypeScript,
  JSON, Markdown and YAML. It does not read Kotlin, Swift, Gradle or Xcode
  files, so passing it says nothing about native code.

## Submodules

A submodule's commits and the parent's pointer are two commits that must
travel together.

1. Commit inside the submodule, on a branch of its own.
2. Push that branch.
3. Stage and commit the submodule pointer in the parent repository.
4. Put both in the same pull request as the code they describe.

- A parent commit that skips the pointer bump leaves the submodule's work
  unreachable. The parent's `git status` shows the pending bump only as a
  bare `M <path>` line, which reads like a stray change and gets left behind.
- A `git checkout` or `git reset` in the parent moves the pointer and can
  detach or rewind the submodule's HEAD without saying so. Run
  `git -C <path> branch --show-current` after any parent-branch change, and
  before committing anything inside the submodule.

## PR Policy

- Do not submit PRs unless all of the following pass: linter, formatter, and
  typechecker. The full test suite runs only in GitHub checks; agents must not
  run it in a session.
- Use the repo's PR template. If no template exists, alert the user.
- Prefer merge commits or rebase merges over squash merges to preserve
  commit history.
- When submitting a PR that resolves an issue, include `Closes #<number>`
  in both the PR body and the merge commit message.
- After merging, comment on the closed issue linking to the merge commit —
  gives the issue a direct pointer for later lookups.
