# Image fit: orchestrator handoff

## State

- Checked against `main` at `0788e03`, which includes the `runs/detection` crash fix (#114) and the new testing rules (#117). Slice C is merged (#118). Slice B is built, but its review found problems to fix first. A and D are not merged yet. Slice E (image change records) was folded into B and D.
- The [contracts file](2026-12-28-image-fit-contracts.md) is the only source for shared names and types.

| Slice | Status | Starts when | Commit |
| --- | --- | --- | --- |
| [A](2026-12-28-image-fit-slice-a.md) | not started | now | none |
| [B](2026-12-28-image-fit-slice-b.md) | built | done | PR #123; its review findings are still open |
| [C](2026-12-28-image-fit-slice-c.md) | merged | done | PR #118 |
| [D](2026-12-28-image-fit-slice-d.md) | not started | part 1 (training seed): now. Part 2: A, B, and C pass their gates | none |

Update this table after each slice.

## How to run it

1. Check that `main` has not changed the files that the slices link to. If it has, fix the plan first.
2. Build A, B, and C one at a time on the assigned branch. Any order works. C first is suggested: it unblocks `runs/detection` and has the riskiest contract.
3. Check each slice against its gate. Then update the table.
4. Build D. Then run the whole-feature check.
5. Update the PR description, and ask the user to review.

Running A, B, and C in parallel needs one branch per slice. Ask the user before creating those branches or starting any agent. Never use a general-purpose agent unless the user names it.

## Prompt for each slice

> Build slice `<X>` from `docs/planning/2026-12-28-image-fit-slice-<x>.md`.
> Read `docs/planning/2026-12-28-image-fit-contracts.md` first.
> Change only the files that your slice owns. Do not change a contract; report the problem instead.
> Return the commit, the files changed, the test results, and any open problem.

## Gates

| Slice | Accept when |
| --- | --- |
| all | Its verification list passes, plus the test files that cover the change, `mypy src`, and `ruff format --check`, with no new `ruff check` errors. The full suite must pass in GitHub checks, which skip draft PRs |
| all | Names, types, and defaults match the contracts exactly |
| A | Unknown facts are `None`, and every model config still composes |
| B | `image_facts.py` and `image_changes.py` import nothing about models or Hydra, and every saved image change has a record |
| C | Existing loader tests pass unchanged |
| D | Every recipe in `conf/runs/` passes the check, the skill holds the guidance table, and a run logs its image changes and seed |

## When something goes wrong

- **A contract does not fit:** stop the slices that use it. Update the contracts file, then their plans.
- **Two slices need the same lines:** the shared-file table decides the owner.
- **A test fails:** find the cause before another attempt. Never skip the test.

## Decisions already made

- Agents start no training runs. The user does the real training at the end, after all slices. Until then, contract tests with mocked models are enough.
- `resize` is the default. Detection uses `pad`.
- `pad` fills the border of a mask with 255, and the loss must ignore it (#120).
- Classification gets one crop per box. Other tasks get one window around all boxes.
- Resizing happens while training loads images. No resized Dataset is saved.
- Every image change is recorded. A deterministic program needs one record of how to repeat it. Any other change needs the exact edit for each image.
- A recorded edit always keeps the original file. Together they are the exact edit.
- Every random seed is set and recorded. One `train.seed` covers a training run.
- B and D must be done before the user's training run, so that the run is recorded.

## Ask the user before

- creating another branch, or starting agents;
- changing a decision above;
- any image build, cloud write, or GPU run. No slice needs one.
