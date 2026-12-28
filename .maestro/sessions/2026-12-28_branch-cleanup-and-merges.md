# Session: branch cleanup, seed rule, and merges
Date: 2026-12-28

Part 1 of 3. See also `2026-12-28_pr131-nifty-pascal-rework.md` and
`2026-12-28_random-seeds-and-albumentations.md`.

## Commands Run
- No Maestro commands. Git and GitHub work only.
- Compared commits `83095ba` and `3a4fed7` with the branch and `main`.
- Set `core.hooksPath=.githooks` so gitleaks runs on every commit.

## Decisions
- The DVC and manifest design on `main` is correct. The old `image_changes` design is obsolete.
- The rounded-edges commit `c09a26b` is wrong.
- Albumentations is the only augmentation library. This is now in `docs/agents/project_instructions.md`.
- Every random seed that changes data or training must be set and recorded. There is a "Random seeds" section in the project instructions.
- Record hardware with each run. Do not pin it.
- Prefer merge commits over squash merges.
- Do not create new branches without asking (saved to memory). The user objected strongly to branch sprawl.

## Files Changed
- `docs/agents/project_instructions.md`: the Albumentations-only rule and the seed rule (#130, merged as `97210ac`).
- `.claude/ALBUMENTATIONS.md`: corrected the worker-seed claim for 2.0.8 (#130).
- `pyproject.toml` and `docs/agents/testing.md`: `as_needed` tests are for the user only (cherry-picked `3b09867`).
- Memory: `project_seed_every_random_operation.md` and `feedback_minimize_new_branches.md`.

## GitHub Actions
- Opened issue #129 for the remaining ruff errors (105).
- Opened PR #130 and merged it.
- Converted #128 to a draft.
- Deleted remote branches `dev/elegant-albattani-wxennh`, `docs-image-fit-plans`, and `docs-albumentations-only`.
- Deleted the local `feat-generic-training-vm` branch. It was merged via #109.

## Open Issues
- The remote `origin/feat-generic-training-vm` still exists. The user hasn't decided.
- The local `docs-random-seed-rule` and `docs-albumentations-only` branches need `git branch -D`. Only the user can run that.
- The user will decide the TorchVision transforms clash in `docs/guide/training.rst:224` and `docs/guide/inference.rst:126` later.
- #127 is a draft.

## Next Steps
1. Delete or keep `origin/feat-generic-training-vm`.
2. Run `git branch -D docs-random-seed-rule docs-albumentations-only`.
3. Fix the ruff errors in #129.
