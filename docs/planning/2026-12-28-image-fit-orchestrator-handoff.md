# Image fit: orchestrator handoff

## State

- Checked against `main` at `041f61d`, which includes the `runs/detection` crash fix (#114). No slice code exists yet.
- The [contracts file](2026-12-28-image-fit-contracts.md) is the only source for shared names and types.

| Slice | Status | Starts when | Commit |
| --- | --- | --- | --- |
| [A](2026-12-28-image-fit-slice-a.md) | not started | now | none |
| [B](2026-12-28-image-fit-slice-b.md) | not started | now | none |
| [C](2026-12-28-image-fit-slice-c.md) | not started | the open question is settled | none |
| [D](2026-12-28-image-fit-slice-d.md) | not started | A, B, and C pass their gates | none |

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
| all | Its verification list passes, plus the full pytest suite and `ruff format --check`, with no new `ruff check` errors |
| all | Names, types, and defaults match the contracts exactly |
| A | Unknown facts are `None`, and every model config still composes |
| B | It imports nothing about models or Hydra |
| C | It works when `details` is `None`, and existing loader tests pass unchanged |
| D | Every recipe in `conf/runs/` passes the check, and the skill holds the guidance table |

## When something goes wrong

- **A contract does not fit:** stop the slices that use it. Update the contracts file, then their plans.
- **Two slices need the same lines:** the shared-file table decides the owner.
- **A test fails:** find the cause before another attempt. Never skip the test.

## Decisions already made

- `resize` is the default.
- Classification gets one crop per box. Other tasks get one window around all boxes.
- Resizing happens while training loads images. No resized Dataset is saved.

## Open question

Should detection images be stretched or padded to a square?

- This plan stretches them (`resize`). `ACTION_ITEMS.md` on `main` asks for padding.
- Stretching is simpler, but changes the shape of animals in non-square images.
- Padding keeps the shape, as Ultralytics does. It adds a `pad` value to `ImageFit` in contract 3, plus a row in slice D's guidance table.

The user decides. Update contract 3 and slices C and D if the answer is padding.

## Ask the user before

- creating another branch, or starting agents;
- changing a decision above;
- any image build, cloud write, or GPU run. No slice needs one.
