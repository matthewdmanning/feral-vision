# Session: IAM open items, issue #87 items 3 and 4
Date: 2026-12-13

## Commands Run
- Read the IAM handoff from the previous session and the agent docs
- Live research (reads only): bucket metadata, Terraform backend, dataset manifests, AI account usage, Cloud Build and Object Lock docs
- Filed issue #87 (5 open items)
- Item 4: removed 4 grants from the AI coding assistant account, disabled it
- Item 3: created `detection-run-operator` with 7 grants, tested impersonation
- Updated issue #87 (items 3 and 4 ticked, status comment)
- /capture

## Decisions
- Dataset bucket is agent-owned, not Terraform-owned: the dataset root was never applied (its backend bucket does not exist).
- Item 3 roles: `compute.instanceAdmin.v1` and `parametermanager.parameterViewer` (project); `iam.serviceAccountUser` on the training VM account; `storage.bucketViewer` and `storage.objectViewer` on the dataset bucket; `storage.objectUser` on the run output bucket; `artifactregistry.reader` on the training image repository. Each role was checked against the permissions the root and preflight use.
- No `serviceAccountTokenCreator` grant for the user: an org domain policy rejects it, and Owner already permits impersonation (tested).
- Cloud calls go through one access token and one Python REST process. Each `gcloud` call opens a console window on Windows.
- User-facing text and GitHub issues use role names ("dataset bucket in `TRAINING_DATA_BUCKET_URI`"), never `<bucket_2>` placeholders.

## Files Changed
- None in the repository. Cloud IAM changed; checkpoints are in the session scratchpad (`checkpoint-issue3-*.json`, `checkpoint-issue4-*.json`).

## Open Issues
- Item 1: decide the 365-day "Unlocked" retention on published objects. Object retention is off on the dataset bucket. It can be turned on only in the console and never turned off. This conflicts with the rule that published Dataset Artifacts are expected to change.
- Item 2: the image build cannot run as a service account. It needs a staging bucket, a `--gcs-source-staging-dir` flag in `build_training_image.sh`, and grants for the identity that starts the build.
- Item 3 remainder: Terraform and preflight do not yet run as `detection-run-operator`.
- Item 5 (run output bucket) is on hold.
- `assets.md` says published Dataset Artifacts are immutable and the dataset bucket has Object Retention Lock. Both statements are out of date.
- Agent prompt fix not applied: replace the "no `gcloud` loop" guardrail with the one-token REST rule.

## Next Steps
1. Have `terraform-engineer` make the detection root and preflight run as `detection-run-operator` (for example the provider `impersonate_service_account` setting).
2. Decide item 1: keep the retention lock (console setting) or remove retention from `dataset_artifact.py`.
3. Propose item 2 grants, the staging bucket, and the build script flag.
4. Edit `.claude/agents/google-cloud-engineer.md` Guardrails with the one-token REST rule; fix the two stale `assets.md` statements.
