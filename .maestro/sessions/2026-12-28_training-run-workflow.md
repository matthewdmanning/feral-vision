# Session: training-run-workflow
Date: 2026-12-28

## Commands Run
- User request: merge PR 111 → merged as `7d48867`.
- /chain → built the `training-run` skill (PR 113), then revised it three times from user feedback.
- User request: read `agent-workflow` → applied its handoff, cost, and retry rules to the skill.
- /capture → This file.

## Decisions
- The workflow writes Hydra configuration only. No script step: Hydra covers every request (user).
- No test run before launch. A table of config checks replaces it, because good instructions replace expensive, flaky runs (user). The config contract tests stay; they compose files and train nothing.
- Dataset preparation is a placeholder. It needs its own workflow and Terraform root. A Dataset with no file in `conf/data/` stops the chain at step 1 (user).
- Check for an existing model registration before adding one (user). The skill describes the three records.
- No restart while the cause is unclear. A failure enters a debug cycle, and another attempt needs the root cause found and fixed (user).
- Separate approval gates for the image build, run settings, launch, and destroy. The operator runs preflight, launch, and destroy.
- `detection` is the first recipe to run (user).
- Fix `detection` in its own PR, after PR 113 and any other open PRs land (user's words: "until this pr and the others land", read as "not until").
- Removed the `agent-workflow` override in `.claude/settings.json`, so Maestro commands can load it (user).

## Files Changed
- `.agents/skills/training-run/SKILL.md`: new; linked from `.claude/skills/` and `.gemini/skills/`.
- `.claude/settings.json`: one `skillOverrides` line removed.
- `ACTION_ITEMS.md`: `detection` failure, its cause, and when the fix starts.

## Verification
- `tests/test_config_contracts.py`: 24 passed, 1 skipped.
- One CPU epoch on synthetic images, before the test run was dropped: `atrw_reid` passed; `detection` failed with YOLO labels and with COCO JSON.
- Not tested: every cloud step of the skill, and the skill against realistic requests.

## Open Issues
- `runs/detection` cannot train. `UltralyticsAdapter.fetch` rebuilds the model for two classes and drops `args`, so `init_criterion()` raises `AttributeError`. In a scratch patch, `model.args = get_cfg()` made one CPU epoch pass. The `native_detector` fixture sets `args` itself, so tests miss it.
- `runs/detection` also cannot read COCO JSON. Its Dataset must have one YOLO label file per image, with classes cat (0) and not-cat (1). See issue 108.
- This cloud session's Google key gets a 403 for the project, so the image, Dataset, and run settings were not checked.
- Images built before PR 111 do not accept the new staging options. A rebuild is needed.
- MLflow names Registered Models after `architecture.id`, so `yolo11n` and `yolo11n_binary` share `yolo11n.pt`.
- The offline registry holds one old entry, `yolo11n-seg`, with a null `location`. The other model configs have no entry; training does not need one.
- `docs/planning/2026-12-14-cloud-training-run.md` still names `runs/detection/` and `detection.sh`, which PR 109 renamed.
- The Dataset preparation workflow and its Terraform root do not exist.

## Next Steps
1. Confirm that PR 113 is merged. The user asked to merge it after its checks pass.
2. Then fix `detection` in its own PR: set `model.args` when the adapter rebuilds the model, remove `args` from the `native_detector` fixture, and test through the adapter.
3. Give the `claude-cloud-agent` key access to the project, or run the cloud checks on the operator's computer.
4. Find or publish a YOLO-label Dataset version for `detection`, with `files` entries in its manifest.
5. Start `/training-run` for `detection`. Expect an image build gate first.
6. Run `/evaluate training-run` against realistic requests.
