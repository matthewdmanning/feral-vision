# Session log: general Hydra data-acquisition workflow (ATRW worked example)

Thread task: "Build a Hydra workflow for the ATRW tiger re-ID dataset".
Repo: matthewdmanning/feral-vision. Branch: `feat/atrw-reid-hydra-workflow` (from origin/main 5278579).
Draft PR #99: https://github.com/matthewdmanning/feral-vision/pull/99. Times are UTC.

## 1. Matthew's instructions, in order

1. 23:59 Dec 16 — "test case: https://storage.googleapis.com/public-datasets-lila/cvwc2019/train/atrw_reid_train.tar.gz
   generate a new workflow to use this. hydra configs must be used as the starting point for all workflows"
2. 00:05 Dec 17 — "yes" to installing the repo's locked Python packages (uv.lock) on the cloud VM.
3. 00:06 — "the download can be a noop"
4. 00:06 — "this is just a test-case to record a workflow: 1. general case 2. gcs-hosted data 3. how to handle zipped datasets"
5. 00:07 — "skip it entirely, a dry-run"
6. 00:10 — "save a log of the session."
7. 00:15 — "include any failures and context helpful for understanding why you made the decisions you did"

Standing guidance from his preferences that shaped the work: plan before coding (commonalities, weaknesses,
success criteria); answer from evidence and name sources; use Context7 for library facts.

## 2. What was inspected and what it showed

Repo evidence (all read in the clone, not assumed):
- `docs/domain/modules.md`, `docs/domain/glossary.md`: two independent workflows, **Data workflow** and
  **Engine workflow**, connected only by versioned Dataset Artifacts. Glossary: "Input acquisition is a
  Cloud Job concern, not a Run Recipe responsibility."
- `docs/agents/program-flow.md`: "Scripts acquire or modify a Dataset only when the requested input is absent."
- `docs/agents/data.md` + `src/sightkit_learn/data/dataset_artifact.py`: the canonical Dataset is
  `images/` + `annotations/`; the publisher also needs a non-empty `dataset-input.json` without a `files` key.
  `scripts/cloud/acquire_data_subset.sh` writes `/workspace/payload` plus a sibling `dataset-input.json`.
- `src/sightkit_learn/config/schema.py` + `store.py`: every group YAML merges onto a ConfigStore
  `*_schema` (struct mode, unknown keys rejected).
- `feral-vision/conf/README.md`, `conf/runs/README.md`, `tests/test_training_deployment.py`: "exactly one
  complete training Run Recipe: runs/detection.yaml". GPU deployment pins it in
  `terraform/runs/detection/locals.tf` and `scripts/runs/container_train.sh`.
- `docs/guide/training.rst`: already documents `train.dataloader` as a Hydra `_target_` spec with a
  `torchvision.datasets.ImageFolder` example — so the Engine side needed config only, no new code.
- `src/sightkit_learn/google_cloud.py` (already on main): `create_service("storage","v1")`,
  `download_object`, anonymous credentials under the cloud agent proxy.
- `feral-vision/scripts/pull_coco_train2017.py`: precedent of refusing an existing export directory.
- Context7 (Hydra docs): `hydra.job.chdir` is off by default since 1.2; primary configs take a schema via
  `defaults: [schema, _self_]`. Context7 (torchvision): ImageFolder sorts class folders alphabetically.

ATRW data (downloaded once into a fresh temp dir, before instruction 5; extracted without keeping owners
or permissions):
- The given URL (139 MB) holds 3,392 images and a LICENSE — **no identity labels**.
- Labels are in a sibling LILA archive `atrw_anno_reid_train.tar.gz` (99 KB): `reid_list_train.csv`
  (headerless `id,filename`, 1,887 rows), `reid_keypoints_train.json`, README.md, LICENSE.
- 107 tigers (ids 0–274), 10–98 images each; 1,505 images are unlabelled. License CC BY-NC-SA 4.0.
- MD5s match the bucket metadata: images d28a2fa65ef8a57ca812551ffc9d64d3, labels 978e87d19a378c08f390f781fe8a3f5a.

## 3. Failures, dead ends and how each was handled

| # | What failed | Cause | What I did |
|---|---|---|---|
| 1 | `xxd` not found while converting the bucket's base64 MD5 | Not installed on the VM | Used Python `hashlib`/`base64` instead. |
| 2 | Tool output cut off (41.5 KB) while reading repo files | Output size limit | Re-read the needed parts with `sed -n`. |
| 3 | Tests could not run at first | No project packages installed; installing what the project lists needs your yes | Asked; you said yes at 00:05; `uv sync --frozen` succeeded. |
| 4 | First script was ATRW-specific (`scripts/acquire_atrw_reid.py`) | Written before you widened the scope (instruction 4) | Deleted it; replaced with a general library module + one entrypoint. Dead end, not committed. |
| 5 | First design refused any existing workspace (COCO precedent) | Conflicted with "the download can be a noop" and program-flow.md's "only when absent" | Changed: a complete workspace (has `dataset-input.json`) is a no-op; an incomplete one is still refused. |
| 6 | "noop" was ambiguous | Could mean skip-if-present or skip entirely | Asked in one line; you answered "skip it entirely, a dry-run". Implemented both: no-op when complete, and `dry_run`. |
| 7 | First run of the entrypoint: `Key 'workspace' is not in struct` | Hydra put the primary config `acquisition/atrw_reid_train` under the `acquisition` package, so fields were at `cfg.acquisition.*`, not root | Kept Hydra's packaging and read `cfg.acquisition`, matching how the repo uses `cfg.data`/`cfg.train`; verified unknown keys are still rejected by the schema. |
| 8 | **Training check crashed**: `AttributeError: 'dict' object has no attribute 'reshape'` in `training/execution.py::ultralytics_loss` | Pinned Ultralytics 8.4.184 returns loss terms as a dict (checked `ultralytics/utils/loss.py`: e.g. `return loss, {"loss": loss.detach()}`); the code assumed a tensor. The existing test mocked the old tensor contract, so CI never caught it. This affects every Ultralytics training path, not just ATRW. | Fixed to accept both shapes (named terms → `native_<name>`); added a test with the real dict contract; separate `fix(training)` commit. Training then ran: loss 1.28 → 0.87 over 2 epochs. |
| 9 | Test `unpack rejects absolute tar member` did not raise | Python's tar `data` filter strips the leading `/` and extracts inside the folder instead of failing — safe, just different from zip | Rewrote the tests per format: tar keeps the member inside the folder; zip refuses it. |
| 10 | Test import error | I imported `ConfigCompositionException` from `omegaconf.errors`; it lives in `hydra.errors` | Fixed the import. |
| 11 | Full suite: 3 errors in `tests/test_dvc_registration.py` (`No such file or directory: 'dvc'`) | The tests call the `dvc` command, which is in `.venv/bin` but not on `PATH` | Re-ran with `.venv/bin` on `PATH`: pass on this branch and on main. Not caused by this PR. |
| 12 | Proxy refused `config.mlflow-telemetry.io` and `analytics.dvc.org` | Telemetry hosts not allowed in this environment | Harmless; nothing depends on them. |
| 13 | Pre-commit hook could not run | It requires `gitleaks`, not installed here; `uv run cz commit` is interactive | Ran `protected_paths.py staged` and `cz check` on each message by hand; wrote messages in Conventional Commit form. gitleaks not run. |
| 14 | CodeQL on PR #99: empty `except ... pass` in a test | My fix for #9 used try/except to accept either behaviour | Replaced with two explicit tests (tar vs zip); commit `904fbb6`. |

## 4. Decisions, alternatives and why

1. **General workflow, ATRW as data only.** Alternatives: an ATRW-specific script (tried, #4), or extending
   `scripts/fetch.py` (it is tied to `runs/detection` and COCO). Chose a library module
   (`sightkit_learn.data.acquisition`) with the steps fetch → verify → unpack → convert → record, so a new
   source is one YAML. Python is only needed for a new label format (a new converter).
2. **Library module rather than a script.** `google_cloud.py` and `dataset_artifact.py` already live in the
   library, tests import library code directly, and the logic is source-independent. The thin Hydra
   entrypoint lives in `feral-vision/scripts/acquire.py`, like `fetch.py`.
3. **Own config group and schema, never in a Run Recipe** — glossary rule in §2. `AcquisitionConfig` and
   `SourceFileConfig` follow the repo's schema-per-group pattern so typos in YAML fail at composition.
4. **GCS via the existing helper** (instruction 4.2). Reused `google_cloud.download_object` instead of adding
   `google-cloud-storage` calls: it already handles the proxy's anonymous credentials (in cloud agent sessions,
   code sends unauthenticated requests and the proxy adds auth). ATRW uses `gs://public-datasets-lila/...` to
   exercise this path; the `https://storage.googleapis.com/...` form also works through the HTTP path.
5. **Archives** (instruction 4.3). Detection by content, not file name, so a mislabelled archive still
   works. Tar uses Python's `data` filter (rejects `..`, escaping links, device files). Zip has no such
   filter, so I check each member for absolute paths, `..` and symlinks myself. Single-file `.gz` is
   decompressed; anything else is kept as is. Archives are treated as untrusted throughout.
6. **Pinned MD5 is required, not optional.** Reproducibility and the repo's provenance focus; a changed
   upstream file should fail loudly. Cost: a new source needs one checksum computed up front.
7. **Atomic workspace.** Everything is staged in a hidden temp dir beside the workspace and moved into place
   in one step, with `dataset-input.json` written last. So a crash never leaves a half Dataset that looks
   complete, and the record's presence is a reliable "done" marker for the no-op.
8. **Workspace layout `payload/` + sibling `dataset-input.json`.** Mirrors `/workspace` in
   `acquire_data_subset.sh` and what the publisher expects, so publication and DVC registration work unchanged.
9. **Dry run** (instruction 5). Prints sources, fetch method, checksums and workspace state; no network, no
   writes. The ATRW YAML sets `dry_run: true` because of your "skip it entirely"; `dry_run=false` acquires.
10. **Converter `class_directories`.** Writes `images/<class>/<file>`, the layout ImageFolder reads, which the
    training guide already documents. Integer labels are zero-padded to 3 digits because ImageFolder sorts
    names alphabetically ("10" before "2"). Unlisted images are left out and counted, not silently dropped.
    The raw label files are kept in `annotations/` so keypoints remain available later.
11. **Engine recipe `runs/atrw_reid`.** Your first message asked for a workflow that uses the data. Model
    `yolo11n-cls` (small; Ultralytics classifiers expect 0–1 inputs without ImageNet normalization, and
    `ultralytics_loss` already scales `uint8`, so the transform only converts and resizes). Closed-set
    identity classification is the simplest trainable framing; true re-ID metrics are not done.
12. **One-recipe rule.** Adding a recipe contradicted the README and a test. Alternatives: put the ATRW
    recipe under `conf/testing/` (wrong: those must be CPU fixtures) or not add a recipe (drops the training
    side). Chose to relax the rule while keeping its purpose: the test now asserts GPU deployment still pins
    `runs/detection`. **Flagged in the PR for your review.**
13. **No downloads in checks.** Conversion was checked with `file://` overrides pointing at the copy already
    on disk (fetched before instruction 5), not a new download. The training check used 12 generated images
    and `yolo11n-cls.yaml` (built from config, so no weights download).
14. **Draft PR**, not ready-for-review, because the brief asked for a draft and the recipe-rule change needs
    your decision.

## 5. Commands run and key results

- `uv sync --frozen` — installed locked packages.
- `python feral-vision/scripts/acquire.py --config-name acquisition/atrw_reid_train` — first failed (#7);
  after the fix, printed the plan, both sources resolved as `gs`, nothing written.
- `... acquisition.bogus=1` — rejected by the schema (as intended).
- Same with `acquisition.dry_run=false` and both URIs overridden to the local archives, into a temp
  workspace — 107 class folders, 1,887 images, 4 annotation files, counts in `dataset-input.json`
  (1,505 unlisted excluded); second run logged "already present; nothing to fetch".
- `python -m sightkit_learn.training.trainer --config-dir feral-vision/conf --config-name runs/atrw_reid`
  on generated data (CPU, 2 epochs) — failed (#8), then passed after the fix; checkpoint written.
- `pytest tests/test_acquisition.py` — 23 passed (after #9 and #10).
- `pytest -m "not network"` — 381 passed, 5 skipped, 3 errors (#11); the 3 pass with `dvc` on `PATH`.
- `ruff format` / `ruff check` — clean.

## 6. Files changed

- `src/sightkit_learn/data/acquisition.py` (new).
- `src/sightkit_learn/config/schema.py`, `config/store.py`, `constants.py`: acquisition schema + timeout.
- `src/sightkit_learn/training/execution.py`: named Ultralytics loss terms (#8).
- `feral-vision/scripts/acquire.py` (new).
- `feral-vision/conf/acquisition/{README.md,atrw_reid_train.yaml}` (new).
- `feral-vision/conf/{data/atrw_reid,model/yolo11n_cls,train/atrw_reid,runs/atrw_reid}.yaml` (new).
- Tests: `tests/test_acquisition.py` (new), `test_training_configuration.py`, `test_training_deployment.py`.
- Docs: `feral-vision/conf/README.md`, `conf/runs/README.md`, `docs/agents/{data,hydra}.md`,
  `docs/guide/{dataset,training}.rst`.

Commits: `6d6106d fix(training): report named Ultralytics loss terms`;
`8a811a8 feat(data): add a general Hydra acquisition workflow with an ATRW example`; `904fbb6 test(data): replace empty except with per-format archive tests` (#14);
this log, committed at Matthew's request (00:16, "add it in the pr").

## 7. Still open

- Your decision on the one-recipe rule change.
- PR #99 CI was still running at 00:17; I'm watching it.
- Not tested: a real `gs://` download (dry run by request), GPU training on full ATRW, the gitleaks hook.
- Not done: a validation split and re-ID metrics (rank-1, mAP); a cloud acquisition image or Cloud Build
  step for `scripts/acquire.py`.
