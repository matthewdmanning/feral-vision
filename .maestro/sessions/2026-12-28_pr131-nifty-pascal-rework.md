# Session: rework dev/nifty-pascal-tc9ofx as PR #131
Date: 2026-12-28

Part 2 of 3.

## Commands Run
- Rebuilt `dev/nifty-pascal-tc9ofx` on `main` at `97210ac` with cherry-picks: code first, docs last.
- Force-pushed with `--force-with-lease`, guarded by the old tip `dfc36e8`.
- Opened draft PR #131. It supersedes the closed #105.
- A Claude subagent checked whether the rest of the codebase agrees with the PR. This was not a diff review.

## Decisions
- Reuse the existing branch name instead of creating a new branch.
- Force-push, because nobody else uses the branch and #105 is closed.
- Fix the root cause in `UltralyticsAdapter.inspect`, not only the registry JSON. Packaged YAMLs are stored relative to the package.
- Pose support and docs go in an issue (#132), not this PR.

## Files Changed (PR #131)
- `training/tracking.py`: MLflow registered names replace `/` and `:` with `--`. Main's `pip_requirements` is kept.
- `conf/model/yolo{11,26}{n,s,m,l,x}-pose.yaml` and the `model_registry.json` entries.
- `materialize_detection_variant.sh` (both copies) uses `publish_dataset_artifact` and records lineage. A new script test was added.
- Docs:
  - Wording updated from "detection deployment" to "training VM deployment".
  - Removed the "broken variant script" gaps.
  - Updated the `ACTION_ITEMS.md` Variant entry.
  - `training-run` SKILL.md now states the `--` naming rule.
  - The API guide lists all 42 modules.
- `UltralyticsAdapter.py` stores `architecture_file` relative to the package, with a test.

## Checks
- Format, ruff and mypy pass. Sphinx shows no warnings.
- pytest: 620 passed and 6 failed, all on Windows only.
  - 5 are the known failures in `test_acquisition.py`.
  - The new script test exits 127 under Git Bash.

## Open Issues
- #131 is a draft, so CI is skipped and the script test has not run on Linux. Tracked in #135.
- #132: implement and document pose and keypoint annotations and models.

## Next Steps
1. Mark #131 ready and confirm the Linux CI result (#135).
2. Work #132 (`PoseAnnotation.load`, pose labels, keypoint augmentation, pose run recipe).
