---
name: safe-worktree-cleanup
description: Safely delete local git branches/worktrees whose remote branch is gone. Checks each worktree for uncommitted changes and skips the one the current shell is inside, using non-forced remove/delete so nothing is silently discarded. Use when cleaning up stale branches after PRs merge.
---

## Steps

1. List branches with a gone remote:
   ```
   git branch -vv | grep ': gone]'
   ```
2. List worktrees in a parseable form:
   ```
   git worktree list --porcelain
   ```
3. Note the current worktree's root:
   ```
   git rev-parse --show-toplevel
   ```
4. For each gone branch that has an associated worktree:
   - If the worktree path equals the current toplevel, **skip it** and
     report "current worktree, not touched".
   - Otherwise check it for uncommitted or untracked changes:
     ```
     git -C <worktree-path> status --porcelain
     ```
     Any output → **skip it** and report "dirty, not touched" with the
     `status --porcelain` output so the user can decide by hand.
   - Otherwise remove it without `--force`, so git itself still refuses if
     this check missed something:
     ```
     git worktree remove <worktree-path>
     ```
5. For each gone branch (worktree removed or none existed), delete it
   without force, so git refuses if it isn't actually merged:
   ```
   git branch -d <branch>
   ```
   If this fails, report it and leave the branch alone rather than retrying
   with `-D`.
6. Report a summary: branches/worktrees removed, and any skipped with the
   reason (current worktree / dirty / not merged).

Never use `git branch -D`, `git worktree remove --force`, or
`git worktree remove -f` in this flow — that's exactly the failure mode
this skill exists to avoid.
