# Session: Google Cloud workflow, gcloud CLI to Python SDK (issue #90)
Date: 2026-12-14

## Commands Run
- Reviewed `docs/planning/2026-12-14-coco-gcs-test-upload.md` for workflow and connection bugs
- Added a masked project lookup from `PROJECT_NAME` (`resolve_project_id.py`)
- Filed issue #90; refactored every `gcloud` connection to Google API clients on `issue-90-gcloud-python-sdk` (from `352e671`)
- Live read-only runs: `resolve_project_id.py`, `load_training_parameters`, `check_training_image.py`, the `dataset.rst` load lines
- Researched official mocks, emulators, and no-change network checks; wrote a test sources reference
- Fixed 2 existing mypy errors in `cloud_preflight.py`
- Committed the user's tracked changes and `models/`; pushed; opened PR #91
- /capture

## Decisions
- Shared helper `sightkit_learn.google_cloud` uses `google-api-python-client` discovery clients with ADC. Reason: already a dependency; the IAM audit set this pattern.
- `gcloud builds submit` and its one-account check stay on the CLI. Reason: the command packs and uploads the source, and an API version needs its own source archive.
- The local parameter provider reads the project from `PROJECT_ID` (set by `resolve_project_id.py --export`). Reason: the ADC quota project names a different project, and the first live run got HTTP 404.
- Run order: resolve the project, then load the training parameters.
- Hand-written mocks of cloud resources are not valid tests (user). Use `HttpMockSequence` / `RequestMockBuilder`, or opt-in live read-only tests. storage-testbench is not useful (user).
- Connectivity Tests use `google-cloud-network-management` `ReachabilityServiceClient`, not the `gcloud` CLI (user). Create and rerun return an LRO; `.result()` gives the `ConnectivityTest`.
- Gitleaks bucket rule allows the test names `gs://bucket`, `gs://data`, `gs://out`, and the `fixture-` prefix.
- Linux-only `skipif` marks are allowed on tests that run Linux tools (user). Memory note `no-windows-workarounds` updated.

## Files Changed
- `src/sightkit_learn/google_cloud.py` — new shared API helper, with `render_parameter`
- `feral-vision/scripts/resolve_project_id.py`, `scripts/runs/wait_for_training.py` — new
- `scripts/cloud/check_training_image.py`, `scripts/cloud/stage_model.py` — replace the `.sh` versions; check gains `--tag`
- `build_training_image.sh`, `materialize_detection_variant.sh`, `runs/detection.sh`, `cloud_preflight.py`, `terraform/preflight/preflight.py` — API clients; template copies kept in step
- `tests/test_google_cloud.py`, `test_resolve_project_id.py`, `test_check_training_image.py`, `test_stage_model.py`, `test_wait_for_training.py` — new; `test_image_operations.py`, `test_cloud_preflight.py` — updated
- `docs/agents/cloudops.md`, `docs/guide/dataset.rst`, `docs/agents/testing.md`, preflight and detection READMEs, agent docs — script names and run order
- `docs/external_refs/2026-12-14-google-cloud-test-sources.md` — new
- `.gitleaks.toml` — test bucket names allowed
- User changes committed: `quality.yml` (`uv sync --locked`), Linux-only test marks, `models/registry/`
- Gitignored, not committed: `scripts/cloud/load_training_parameters.local.sh` (now uses `render_parameter`)

## Open Issues
- `tests/test_image_operations.py` still uses hand-written `gcloud` and `uv` stubs. They do not meet the mock rule.
- `RecordingHttp` in `tests/test_google_cloud.py` duplicates `HttpMockSequence.request_sequence`.
- Not run live: the image build, model staging, dataset materialization, both preflights, the training wait loop. `terraform/preflight/preflight.py` had the largest rewrite and has no behavior test.
- `google-cloud-network-management` is not a dependency. The `rerun_connectivity_test` details came from a truncated page.
- No opt-in `live` pytest marker exists yet.
- PR #91 CI not yet checked. Dependabot reports 70 alerts on `main`.

## Next Steps
1. Check PR #91 CI and fix any failures.
2. Decide the fate of the stubs in `tests/test_image_operations.py`: delete them or replace them with an opt-in live build.
3. Replace `RecordingHttp` with `HttpMockSequence.request_sequence`.
4. Add an opt-in `live` pytest marker with read-only tests for project lookup, parameter render, image list, and `zones.get`.
5. Run `terraform/preflight/preflight.py` once as an operator before the next training run.
