# Data versioning and augmentation: recipe-first reassessment

Date: 2026-12-12. Scope: research and design recommendation. No code changed.
This replaces the data-tracking parts (sections 5.2, 6.2 and step 5 of
section 8) of `2026-12-12-mlops-stack-adversarial-eval.md`. It also replaces
the earlier version of this file (see Git history), which kept DVC.

## 1. Verdict

- **Yes. A small recipe ledger is more effective here than DVC, DataChain
  or lakeFS.** All three identify a dataset by a *snapshot of its output
  files*. The requirement is the opposite: identify a dataset by the *exact
  recipe that rebuilds it*, and do not keep the output.
- Do not build a "Git for data". Use Git itself for history, diff, tags and
  branches. The custom part is only:
  1. a recipe schema, written as Hydra config;
  2. a canonical hash, the **certificate**;
  3. a replayer that rebuilds a dataset from its recipe;
  4. a verifier that checks the rebuilt files against the certificate.
- Raw sources are stored once, immutable, with the existing publisher.
  Augmented variants are never stored. They are rebuilt before training and
  checked against the certificate's output digest.
- **Remove DVC.** It is 42 direct dependencies (including Celery and a
  telemetry client) for a model that does not fit. Its 782-line wrapper goes too.
- **Still the blocker:** cloud training has no fixed validation set (F1).
  No versioning design makes two augmentation experiments comparable until
  that is fixed.

## 2. Requirements

| ID | Requirement | Source |
| --- | --- | --- |
| D1 | Each dataset has a unique, one-to-one identity. | data_flow_audit |
| D2 | Root sources can be located from the identity. | data_flow_audit |
| D3 | Lineage: one link to the parent, plus the change applied. | data_flow_audit |
| D4 | The record is the exact recipe: seeds and package versions included, with a hashed certificate. | owner, this session |
| D5 | The diff between versions is a recipe: augment, add items, remove items. | owner |
| D6 | Do not save every augmented version. | owner |
| D7 | One user. Storage cost is never a constraint. | owner |
| D8 | MIT Albumentations 2.0.8 stays. No AlbumentationsX. | owner |
| D9 | No GCS Object Versioning. | owner |
| D10 | Training is separate and runs on the GPU. MLflow records which data trained a model. | owner |
| D11 | Inference-made data records the model's identity. | data_flow_audit |
| D12 | Free, no lock-in, one tool per function, agent-readable. | owner |

## 3. Why the packages miss

| Need | DVC | DataChain | lakeFS | Recipe ledger |
| --- | --- | --- | --- | --- |
| Identity from recipe, not output (D4, D6) | ✘ hashes outputs; recipe only as `params` | ◐ stores the producing script and dependencies; identity is the saved version | ✘ commits snapshot files | ✔ by design |
| Seeds and package versions in the certificate (D4) | ◐ only as a hash of `uv.lock` listed as a dependency | ✘ not captured as data (not found in docs read) | ✘ | ✔ explicit |
| Item-level add/remove as the diff (D5) | ✘ folder snapshots | ◐ via filters in code | ◐ file diffs | ✔ explicit ops |
| Works without object versioning (D9) | ✔ with cached copies; ✘ in place | ✔ only if objects are never overwritten | ✔ | ✔ sources are immutable |
| Stores no variants (D6) | ◐ `cache: false` outputs | ◐ if `map` writes no files | ✘ | ✔ |
| Weight | 42 direct deps; `dvc-gs` adds `gcsfs` | 38 direct deps, including `litellm`, `huggingface_hub`, Azure and S3 clients | server + database | stdlib + existing deps |
| Agent docs | poor (owner) | good | fair | one schema page we write |
| One user (D7) | fine | fine; its paid shared registry is not needed | overkill | fine |

Counts are the non-optional `requires_dist` entries on PyPI, 2026-12-12.
lakeFS is out: a server and a database to store snapshots we do not want.

The deciding point: DVC and DataChain *can* be bent to store recipes. Then
you carry a large package while using little of it. The recipe, the
certificate and the replay check still have to be written by hand.

## 4. The recipe ledger

### 4.1 Objects

| Object | What it is | Where it lives | Identity |
| --- | --- | --- | --- |
| **Source** | A published, immutable root dataset: raw acquisition, or inference output | GCS prefix + `dataset-artifact.json` (existing publisher) | SHA-256 of the manifest |
| **Recipe** | Parent + ordered ops + seed + pinned environment | Hydra YAML under `feral-vision/conf/dataset/`, resolved and committed as JSON | SHA-256 of canonical JSON = **recipe ID** |
| **Certificate** | Recipe ID + expected output digest + build environment | `data/certificates/<recipe-id>.json` in Git | its own SHA-256 |

### 4.2 Recipe operations (the diff)

| Op | Fields | Notes |
| --- | --- | --- |
| `add` | `source`: Source ID; `items`: list of relative paths, or `all` | Pulls items from another immutable Source |
| `remove` | `items`: list of item IDs | Item ID = relative path; its SHA-256 is checked |
| `augment` | `pipeline`: Albumentations `to_dict()` output; `bbox_params`; `seed`; `per_item: true` | Replaces items with augmented copies |
| `map_labels` | `mapping`: class ID map | e.g. COCO → cat / not-cat |
| `convert` | `format`: `coco` or `yolo` | Fixes the YOLO/COCO split (F7) |

A recipe has exactly one parent: a Source or another recipe ID. A version
diff is therefore "parent + these ops". `git diff` shows it as text.
A `diff A B` command resolves both chains. It reports items added, items
removed, op parameters changed and package versions changed.

### 4.3 Determinism rules

- **Per-item seeds, not per-position.** Seed each item with
  `sha256(recipe_seed ‖ item_id)`. The current code uses `seed + index` over a
  sorted file list (`augmentations.py:600`). Adding one image there shifts
  every later image's augmentation. The diff would stop being local (F3).
- Serialize pipelines with Albumentations `to_dict()`. Store that, not the
  hand-written op list. `A.from_dict()` rebuilds it (S4).
- Record `save_applied_params=True` output during the reference build. Store
  its digest in the certificate, not the full list. This is a check, not data.
- Pin the environment: training image digest, `uv.lock` SHA-256, Python
  version, and installed versions of `albumentations`, `opencv-python`,
  `numpy`, `pycocotools`. Replay refuses a different environment.
- Canonical JSON: sorted keys, no spaces, UTF-8, finite floats only. That is
  enough for one producer. RFC 8785 is the standard if needed later.

### 4.4 Certificate format

Use the public in-toto Statement / SLSA provenance shape. It is a well
known JSON layout, so agents and tools already understand it. Do not sign it
and do not add the `in-toto` package. Verify the field names against the
SLSA v1 spec before writing code (S5).

```json
{
  "_type": "https://in-toto.io/Statement/v1",
  "subject": [{"name": "dataset/cat-vs-not-cat-heavy",
               "digest": {"sha256": "<output tree digest>"}}],
  "predicateType": "https://slsa.dev/provenance/v1",
  "predicate": {
    "buildDefinition": {
      "buildType": "feral-vision/dataset-recipe/v1",
      "externalParameters": {"recipe": {"...": "resolved recipe"}},
      "resolvedDependencies": [
        {"uri": "gs://BUCKET/datasets/coco/raw/dataset-artifact.json",
         "digest": {"sha256": "<source manifest>"}},
        {"uri": "oci://REGISTRY/training@sha256:<image>"},
        {"uri": "file:uv.lock", "digest": {"sha256": "<lock>"}},
        {"uri": "git+https://github.com/OWNER/feral-vision@<commit>"}
      ]
    },
    "runDetails": {"builder": {"id": "feral-vision/dataset-replay/v1"}}
  }
}
```

- **Recipe ID** = SHA-256 of `buildDefinition`. Known before any build.
- **Output digest** = SHA-256 over the sorted lines `path\tsha256` of the
  rebuilt files. Recorded on the first build. Checked on every later build.

### 4.5 Workflow

All data commands run outside training, on any CPU machine.

```text
author   conf/dataset/<name>.yaml                 (Hydra: parent, ops, seed)
certify  build once, write certificate, git commit + tag data/<name>/<n>
diff     compare two recipe IDs
replay   rebuild from certificate into a scratch directory, verify digest
```

On the GPU VM, before training:

1. Copy the Sources named in the certificate (they are immutable).
2. `replay` the recipe on the VM's CPUs. Verify the output digest. Stop on
   mismatch.
3. Train. MLflow logs the certificate as an artifact. It logs the recipe ID
   as the dataset digest with `MetaDataset(digest=…)`. Runs are then
   searchable by `datasets.digest`.

Nothing augmented is uploaded or kept.

### 4.6 Inference-made data (D11)

Do not replay inference. Publish its predictions as a new immutable
**Source**. Put the MLflow model URI (`models:/name/version`) and the
inference config in that Source's manifest. Recipes then build on it like
any other Source.

## 5. Adversarial review of the ledger

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Replay is not byte-identical | OpenCV may round differently on other CPU types or builds. Then the digest check fails. | Replay only inside the pinned training image. Run a two-machine test first: two VM types, same certificate, compare digests. If they differ, record the reference machine type in the certificate. |
| Sources can disappear | Retention is "Unlocked" with a retain-until date. After it, objects can be deleted. A recipe is only as durable as its Sources. | Set retention far longer than any experiment's life, or lock a bucket retention policy. Storage is not a constraint. |
| Replay costs GPU-VM time | Augmentation runs on CPU while the GPU waits. | Use the VM's CPUs in parallel. If too slow, replay on a cheap CPU VM into a scratch prefix with a short lifecycle rule. That is a cache, not a record. |
| Custom code to maintain | One user, no community fixes. | Keep it small: about 300–500 lines (estimate). Use standard formats: in-toto shape, canonical JSON, Albumentations `to_dict`. Test with the two-machine check and an add/remove/augment round trip. |
| Albumentations 2.0.8 is frozen | No bug fixes. | Pin it. Freezing helps replay. The certificate pins the version, so a change is visible. |
| Recipe chains get long | Replay cost grows with depth. | Allow at most one recipe level on top of a Source. To go deeper, materialize and publish a new Source. |
| Hand-edited JSON drifts from Hydra | Two sources of truth. | Recipes are authored only in Hydra. `certify` writes the JSON. Never edit it. |

## 6. Size against today

| Today | Lines (approx.) | After |
| --- | --- | --- |
| `dvc_vm_environ/` (code, docs, tests) | 1,554 | removed |
| `register.sh`, DVC image build files, `test_dvc_registration.py` | ~500 | removed |
| `dvc`, `dvc-gs` dependencies | 42 + 2 direct deps | removed |
| `materialize_detection_variant.sh` (broken) | 100 | replaced by `replay` |
| Recipe ledger | — | ~300–500 new (estimate) |
| Existing publisher, manifest | kept | used for Sources |

## 7. Comparing two augmentation experiments and their models

1. **Fix validation first (F1, F2).** Publish one unaugmented evaluation
   Source. Every training run validates on it. Pick checkpoints on its metric.
2. Write two recipes that differ only in the `augment` op. `diff` shows exactly that.
3. Train each. MLflow logs recipe ID, certificate, augmentation parameters
   and the evaluation Source ID.
4. Compare in the MLflow compare view. Recipes: `diff`. Samples: the existing
   `write_augmentation_preview_html`. Predictions, optional: FiftyOne, already
   installed, as a viewer only.

## 8. Findings carried forward

| # | Sev | Finding | Evidence |
| --- | --- | --- | --- |
| F1 | **H** | Cloud training runs no validation. Checkpoints are chosen by training loss on augmented data. | `run_outputs.py:193`; `trainer.py:267-272` |
| F2 | **H** | `DataConfig.val_split` is declared and never read. | `config/schema.py:26` |
| F3 | H | Seeds are `seed + index` over a sorted list. Adding or removing one item changes every later item. | `augmentations.py:600` |
| F4 | M | Per-item applied parameters are not recorded. 2.0.8 supports `save_applied_params`. | 2.0.8 wheel `core/composition.py:116` |
| F5 | M | Two augmentation paths; `run_augment_stage` ignores annotations. | `augmentations.py:516-558` vs `560-622` |
| F6 | M | `materialize_detection_variant.sh` imports a missing publisher and writes YOLO where preflight needs COCO. | `docs/agents/data.md` |
| F7 | L | DVC sends usage analytics by default through `iterative-telemetry`. Moot if DVC is removed. | DVC `requires_dist` on PyPI |

## 9. Decisions for the owner

1. Where does replay run: on the GPU VM (simplest), or a CPU VM with a
   short-lived scratch cache (faster GPU start)?
2. Source retention: how long must raw Sources outlive their recipes?
3. Recipe depth: allow only one recipe level on a Source? This keeps replay short.

## 10. Sources

| # | Claim | Source |
| --- | --- | --- |
| S1 | Dependency counts for `dvc`, `dvc-gs`, `datachain` | PyPI JSON `requires_dist`, read 2026-12-12 |
| S2 | DVC `dvc.lock` records dependency hashes and params; outputs are hashed | https://github.com/treeverse/dvc.org/blob/main/content/docs/user-guide/project-structure/dvcyaml-files.md |
| S3 | DataChain records producing script and dependencies per version; local SQLite DB | https://github.com/datachain-ai/datachain/blob/main/README.md |
| S4 | Albumentations `to_dict`/`from_dict`, `Compose(seed=…, save_applied_params=True)` | https://github.com/albumentations-team/albumentations/blob/main/_autodocs/api-reference/composition.md; confirmed in the 2.0.8 wheel |
| S5 | in-toto Statement with SLSA provenance predicate (`buildDefinition`, `runDetails`) | https://slsa.dev/provenance/v1-rc2 and https://docs.docker.com/build/metadata/attestations/slsa-definitions/ |
| S6 | MLflow `MetaDataset(source, name, digest, schema)`; search by `datasets.digest` | `docs/data_flow_audit/mlflow_dvc_findings.md`; https://mlflow.org/docs/latest/ml/search/search-runs/ |
| S7 | MIT Albumentations ends at 2.0.8 | https://albumentations.ai/blog/2025/01-albumentationsx-dual-licensing/ |
