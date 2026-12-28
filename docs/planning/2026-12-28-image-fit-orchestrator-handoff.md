# Image fit: orchestrator handoff

## State

- Checked against `main` at `0788e03`, which includes the `runs/detection` crash fix (#114) and the new testing rules (#117). Slice C is merged (#118). Slice B is in review (#123).
- The [contracts file](2026-12-28-image-fit-contracts.md) is the only source for shared names and types.

| Slice | Status | Starts when | Commit |
| --- | --- | --- | --- |
| [A](2026-12-28-image-fit-slice-a.md) | built, no PR yet | done | branch `feat-model-input-size-detection` |
| [B](2026-12-28-image-fit-slice-b.md) | in review | done | PR #123 |
| [C](2026-12-28-image-fit-slice-c.md) | merged | done | PR #118 |
| [D](2026-12-28-image-fit-slice-d.md) | part 1 (training seed) built, part 2 not started | part 2: A and B are merged | part 1: branch `feat-recorded-training-seed`, no PR yet |

Update this table after each slice. The [change list](2026-12-28-image-fit-agent-changes.md) says what each agent changed.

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
| B | `image_measurements.py` imports nothing about models or Hydra, and the same config gives the same augmented images |
| C | Existing loader tests pass unchanged |
| D | Every recipe in `conf/runs/` passes the check, the skill holds the guidance table, and a run logs its seed |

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
- These changes only conform data to a model, for training or inference. They are not a standalone module.
- The existing tools record changes: Hydra config, DVC, and `dataset-artifact.json`. Add no new versioning code.
- Images and labels change only through operations in the Hydra config, never by hand.
- Every random seed is set and recorded. One `train.seed` covers a training run.
- D part 1 must be done before the user's training run, so that the run can be repeated.

## Ask the user before

- creating another branch, or starting agents;
- changing a decision above;
- any image build, cloud write, or GPU run. No slice needs one.
