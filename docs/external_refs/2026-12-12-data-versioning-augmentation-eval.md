# Data versioning and augmentation tracking: reassessment

Date: 2026-12-12. Scope: research and recommendation only. No code changed.
This replaces the data-tracking parts (sections 5.2, 6.2 and step 5 of
section 8) of `2026-12-12-mlops-stack-adversarial-eval.md`. That review
treated data tracking as "freeze a folder". It missed the data lifecycle
in `docs/data_flow_audit/instructions.md`.

## 1. Verdict

- **Keep DVC, but use different parts of it.** The project uses the
  weakest part (`dvc add` into an opaque cache) and wraps it in 782 lines.
  It skips the parts that fit: version-aware GCS imports, `dvc.yaml` stages,
  `matrix` variants, `dvc.lock` and `dvc params diff`.
- Used that way, DVC covers versioning and augmentation lineage. Git is the
  free, shared catalogue. No server is needed.
- **The runner-up is DataChain.** It has better lineage and agent-ready docs.
  Its shared catalogue needs the paid DataChain Studio. That is lock-in for
  any team of more than one person.
- **Comparing augmentation experiments does not work today, with any tool.**
  Cloud training runs no validation. The best checkpoint is picked by
  training loss on the augmented data itself. A fixed, unaugmented
  evaluation dataset must come first. See F1.
- Training stays on the GPU VM. No data tool runs there. The VM copies
  files listed in a DVC record and checks them.

## 2. Requirements

From the user, this session and `docs/data_flow_audit/instructions.md`:

| ID | Requirement |
| --- | --- |
| D1 | Each dataset has a unique, one-to-one identity. |
| D2 | Root sources can be located from the identity. |
| D3 | Lineage: one link to the parent dataset. |
| D4 | Lineage: the changes applied to each item. |
| D5 | Data made by model inference records the model's identity. |
| D6 | Data lives in GCS. Training VMs are ephemeral and always copy data in. |
| D7 | The records travel with staged data. MLflow records which data trained a model. |
| D8 | Two augmentation experiments and their models are easy to compare. |
| D9 | Git-like version control: history, diff, tags. |
| D10 | Versioning and augmentation run apart from training. Training uses a GPU. |
| D11 | Free. No vendor lock-in. One package per function. |
| D12 | Documentation an agent can follow without drifting into cookbook patterns. |

## 3. What the repository does today

| Lifecycle step | Current mechanism | Gap |
| --- | --- | --- |
| Acquire and register | `publish_dataset_artifact` writes immutable GCS objects and `dataset-artifact.json` | Not under version control. No DVC record. |
| Register (DVC) | `register.sh` (`dvc add` + `dvc push`) and `dvc_vm_environ/` | No remote configured. Zero `.dvc` files in Git. |
| Augment | `materialize_detection_variant.sh` calls `materialize_detection_variant` | Script imports a publisher that does not exist. Writes YOLO; preflight needs COCO. Per-item parameters not recorded. |
| Parent link | `source_artifact_uri` plus recipe in the variant manifest | Planned in the broken script only. |
| Stage to GPU | `gcloud` copy of payload + manifest; SHA-256 of the manifest checked | Files are not checked against the manifest. |
| Record in MLflow | Manifest SHA-256 as a param, manifest as an artifact | Silent when missing. Not a searchable MLflow dataset. |
| Compare experiments | Not possible. See F1 | |

## 4. Failure modes found in this pass

| # | Sev | Failure mode | Evidence |
| --- | --- | --- | --- |
| F1 | **H** | Cloud training runs no validation. `run_outputs.train` calls `trainer.fit(train_loader)` with no validation set. The checkpoint monitor falls back to `train_loss`. Variants A and B are then scored on different, augmented data. Their models cannot be compared. | `feral-vision/scripts/runs/run_outputs.py:193`; `src/sightkit_learn/training/trainer.py:267-272` |
| F2 | **H** | `DataConfig.val_split` exists but nothing reads it. A split from an augmented variant would still be augmented, and would differ by variant. | `src/sightkit_learn/config/schema.py:26`; no other references |
| F3 | H | DVC is used only through `dvc add`. Its remote is content-addressed and unreadable without DVC. So the project wrote `dvc_vm_environ` (782 lines) to stage data on VMs. DVC's version-aware GCS mode avoids this. | `dvc_vm_environ/workflow.py`; DVC import-url docs (S1) |
| F4 | H | Per-item augmentation parameters are lost. Only the recipe and a base seed are kept. The pinned Albumentations 2.0.8 can record them (`save_applied_params=True`). | `augmentations.py:560-620`; 2.0.8 wheel `core/composition.py:116` |
| F5 | M | The augmentation library is frozen. MIT Albumentations ended at 2.0.8 (May 2025). Its successor, AlbumentationsX, is AGPL-3.0 (2.7.4 on PyPI). | PyPI; S7 |
| F6 | M | The dataset bucket has Object Versioning off. DVC's version-aware mode on GCS requires it. | `docs/agents/data.md`; S2 |
| F7 | M | Two augmentation code paths. `run_augment_stage` is image-only and ignores annotations. `materialize_detection_variant` handles boxes. | `augmentations.py:516-558` vs `560-622` |
| F8 | M | Earlier agents followed DVC cookbook examples into wrong workflows. The user flagged infinite-loop risks. This is a documentation cost, not a tool defect. | `docs/data_flow_audit/instructions.md` |

## 5. DVC capabilities, reassessed

Checked against DVC 3.67.1 docs (S1–S4) and its wheel (S5).

| Capability | Command or file | Used here? | Meets |
| --- | --- | --- | --- |
| Track a folder in Git | `dvc add` → `.dvc` with MD5 `.dir` hash | Wrapped, never committed | D1, D9 |
| Track data in place in GCS, per-file generation | `dvc import-url --version-aware --no-download gs://…` records `relpath`, `etag`, `size`, `version_id` per file; nothing is copied to a remote | No | D2, D6 |
| Write tracked outputs to GCS under readable paths | Remote options `version_aware` and `worktree` (in the 3.67.1 config schema) | No | D6 |
| Parent link and recipe for derived data | `dvc.yaml` stage `deps` + `params` + `outs`; `dvc.lock` stores their hashes and values | No | D3 |
| One stage per augmentation variant | `matrix:` stages, e.g. `augment@heavy` | No | D8 |
| Track params from any YAML file | `params: - feral-vision/conf/augmentation/heavy.yaml:` (whole file) | No | D3, D11 (no second composer) |
| Recipe diff between versions | `dvc params diff`, `git diff dvc.lock` | No | D8, D9 |
| Rerun only what changed | `dvc repro` | No | D10 |
| Import from another Git repo with a locked revision | `dvc import` records `repo.url` and `rev_lock` | No | D2, D3 |
| Free-form metadata | `meta:` in `.dvc` files | `dvc_vm_environ` only | D5 |
| DataChain datasets as dependencies | `dvc dataset add --dc NAME` | No | interop |
| Experiments, Studio, model registry (`dvc exp`, GTO) | — | No | Not needed. MLflow owns runs and models |

What DVC cannot do:

- Per-item changes. It hashes files; it does not know what was done to them.
  Write `applied_params.jsonl` as a stage output instead (F4).
- A queryable catalogue. Lineage lives in Git history and `dvc.lock`. Answer
  questions with `git log`, `dvc params diff` and MLflow search.
- Training metrics. GPU training happens elsewhere. MLflow holds them.

DVC failure modes that remain:

- **Agent docs.** Fix with a short project command contract: the eight
  commands in section 8, and nothing else. Forbid `dvc exp`, Hydra
  composition and Studio.
- **Maintenance.** Last release 3.67.1 on 2026-03-31. The repository is
  moving to the lakeFS organisation (S6). Pin it. The records are plain
  YAML, so leaving DVC later loses no data.
- **Git coupling.** Records mean nothing until committed. Cloud Build
  publication must commit, or hand the record back to a human to commit.
- **Bucket versioning.** Version-aware mode needs Object Versioning on (F6).
  Objects here are never overwritten, so it adds little cost.

## 6. Alternatives

### 6.1 Discovery and quick filter

Versions from PyPI, read 2026-12-12.

| Tool | Latest | Decision |
| --- | --- | --- |
| DVC | 3.67.1, Apache-2.0 | **Survivor** |
| DataChain | 0.63.3 (2026-12-09), Apache-2.0 | **Survivor** |
| lakeFS | server; SDK 1.88.0 lists BUSL-1.1 on PyPI | **Survivor**, licence to confirm |
| Manifest + MLflow lineage runs | project code | **Survivor** (the previous recommendation) |
| Oxen | `oxenai` 0.70.2 | Discard. Self-hosted server stores data on its own disk; its release notes say S3 is not yet in open source. Fails D6 |
| git-annex | 10.20261208, AGPL | Discard. No pipeline lineage. GCS only through add-ons. Docs harder than DVC's |
| Git LFS | — | Discard. Needs an LFS host; not GCS. No lineage |
| Hugging Face Hub / Xet | `hf-xet` 1.8.2 | Discard. Hosted by one vendor |
| Pachyderm | SDK 2.12.2 (2025-01) | Discard. Kubernetes; stale |
| Quilt | 8.1.0 | Discard. S3-first |
| Dolt, Delta Lake, Lance | — | Discard. Table formats, not image folders |
| ClearML Data, W&B Artifacts | — | Discard. SSPL server or paid SaaS |
| FiftyOne | 1.22.1, Apache | Not a versioner. Kept as an optional viewer (section 7) |

### 6.2 Survivors compared

✔ meets, ◐ partly, ✘ fails.

| Need | DVC (re-scoped) | DataChain | lakeFS | Manifest + MLflow |
| --- | --- | --- | --- | --- |
| D1 identity | ✔ `.dir` MD5 + stage name | ✔ `name@version` | ✔ commit ID | ✔ manifest SHA-256 |
| D2 root sources | ✔ URL + generation per file | ✔ `File.source/path/version/etag` | ✔ zero-copy import | ◐ free-text fields |
| D3 parent link | ✔ `dvc.lock` deps | ✔ recorded automatically | ◐ commit metadata by hand | ◐ tags by convention |
| D4 per-item changes | ◐ extra output file | ✔ columns on each row | ✘ | ◐ extra artifact |
| D5 inference model | ◐ `meta:` | ✔ column | ◐ metadata | ◐ field |
| D6 data in GCS, no copies | ✔ with version-aware mode | ✔ indexes in place | ✔ | ✔ |
| D7 GPU VM needs no tool | ✔ read YAML, `gcloud` copy by generation | ✔ export a file list | ✘ needs `lakectl` or S3 gateway | ✔ |
| D9 history, diff, tags | ✔ Git | ◐ immutable versions; script/dependency diffs; no branches | ✔ branches, merge, diff | ✘ |
| Shared catalogue, free | ✔ Git | ✘ local SQLite; sharing needs paid Studio | ✔ but runs a server + database | ✔ on the MLflow server |
| D11 free, no lock-in | ✔ | ◐ fine for one user; lock-in for teams | ◐ licence conflict to resolve | ✔ |
| D12 agent docs | ✘ cookbook-heavy; needs a contract | ✔ ships agent docs and skills | ◐ | n/a (own code) |
| Health | ◐ slowing releases | ✔ very active, but 0.x and changing | ✔ active | own code |
| Running cost | none | none (one user) | always-on server + Postgres | none extra |

### 6.3 Reading the table

- **DVC** loses only on docs and release pace. Both are manageable. It is
  the only option with free Git versioning *and* a free shared catalogue.
- **DataChain** fits the lineage requirements best. Its catalogue is a local
  SQLite file. Cloud Build and other ephemeral workers would have to fetch,
  lock and return that file on each job. The shared registry is a paid
  Studio feature. Choose it only if one person runs all data work.
- **lakeFS** is the strongest "Git for data". It costs an always-on server
  and database for a small project. The PyPI listing for its Python SDK
  says BUSL-1.1, while its docs say Apache-2.0 (S8). Resolve that before use.
- **Manifest + MLflow** is not version control. It fails D9.

## 7. Comparing two augmentation experiments and their models

The tool does not fix this. The experiment design must allow it first.

1. **Hold one evaluation dataset fixed.** Register an unaugmented split once,
   with its own DVC record. Every training run validates on it (F1, F2).
   Never derive it from a variant.
2. **One DVC stage per variant.** `augment@<name>` reads the raw import and
   the variant's Hydra YAML. It writes the variant and `applied_params.jsonl`.
3. **Train each variant on the GPU.** The training run logs to MLflow:
   - the variant's `dvc.lock` entry as an artifact;
   - the variant's output MD5 as an MLflow dataset (`log_input`) with the
     training context, and the evaluation set with an evaluation context;
   - the augmentation recipe as params (`augmentation.name`, each op);
   - the Git commit as a tag.
4. **Compare.**
   - Recipes: `dvc params diff` between the two variants.
   - Samples: the existing `write_augmentation_preview_html`.
   - Metrics: MLflow compare view on the two runs. All metrics come from the
     same evaluation set.
   - Predictions, optional: FiftyOne is already a dependency. It can show both
     models' detections on the same evaluation images. Treat it as a viewer
     only, not a record.

## 8. Proposed DVC contract (the only commands agents may use)

```bash
# once: version-aware remote on the dataset bucket (needs Object Versioning on)
dvc remote add -d datasets gs://BUCKET/dvc
dvc remote modify datasets version_aware true
dvc remote modify datasets worktree true      # verify on a trial bucket first

# register a raw root source in place, per-file generations recorded
dvc import-url --version-aware --no-download gs://BUCKET/raw/<source> data/raw/<source>

# augment every variant; dvc.lock records parent hash + recipe + outputs
dvc repro augment            # matrix stage: augment@<variant>

# publish variant outputs; commit records; tag
dvc push
git add dvc.yaml dvc.lock data/raw/*.dvc && git commit -m "data: <variant>"
git tag data/<variant>/v1

# compare recipes
dvc params diff data/<a>/v1 data/<b>/v1
```

Sketch of the stage. Hydra composes; DVC only tracks the file. The
`cmd` needs a Hydra entrypoint that knows `feral-vision/conf/` and calls
the annotation-aware path; today's `main` has neither (F7).

```yaml
stages:
  augment:
    matrix:
      variant: [standard, coco_animals_detection_augmented]
    cmd: python -m sightkit_learn.data.augmentations augmentation=${item.variant}
    deps:
      - data/raw/coco-animals
      - src/sightkit_learn/data/augmentations.py
    params:
      - feral-vision/conf/augmentation/${item.variant}.yaml:
    outs:
      - data/variants/${item.variant}
```

The GPU VM reads the record and copies each file by generation with
`gcloud storage cp gs://BUCKET/<path>#<generation>`. It checks each MD5,
then trains. The image does not need DVC.

Unverified, test on a trial bucket before adoption:

- `worktree` remote behaviour on GCS for stage outputs, and whether their
  records list per-file generations.
- `${item…}` interpolation inside a `params` file path.
- Versioning cost on the dataset bucket with the retention lock in place.

## 9. What changes against the previous recommendation

| Item | Before | Now |
| --- | --- | --- |
| DVC | Remove | Keep; replace `dvc_vm_environ`, `register.sh` and the custom manifest with plain DVC records |
| Data record on the GPU VM | `dataset-artifact.json` | The DVC record (`.dvc` or `dvc.lock` entry) |
| Augmentation lineage | Manifest fields | `dvc.lock` + `applied_params.jsonl` |
| MLflow | Dataset digest = manifest SHA-256 | Dataset digest = DVC output MD5; record logged as an artifact |
| New prerequisite | — | Fixed evaluation dataset and validation in cloud training |
| Unchanged | Hydra as sole control point; one MLflow server; no pipeline framework for training | same |

## 10. Decisions for the owner

1. Turn on Object Versioning for the dataset bucket? DVC's version-aware
   mode needs it. Terraform owns the bucket.
2. Does more than one person run data work? If not, DataChain becomes a
   strong alternative to DVC.
3. Augmentation library: stay on the frozen MIT Albumentations 2.0.8, or
   plan a move to Kornia (Apache-2.0, 0.9.2) or torchvision v2 (BSD)?
   Kornia records sampled parameters for replay (S9). AlbumentationsX is AGPL.

## 11. Sources

| # | Claim | Source |
| --- | --- | --- |
| S1 | `import-url --version-aware` records `version_id`, `etag`, `relpath` per file; pulls from source, pushes nothing | https://github.com/treeverse/dvc.org/blob/main/content/docs/command-reference/import-url.md |
| S2 | GCS cloud versioning requires Object Versioning enabled | https://github.com/treeverse/dvc.org/blob/main/content/docs/user-guide/data-management/cloud-versioning.md |
| S3 | `dvc.lock` records dep hashes and param values; `matrix` stages; params from custom files | https://github.com/treeverse/dvc.org/blob/main/content/docs/user-guide/project-structure/dvcyaml-files.md |
| S4 | `dvc import` records `repo.url` and `rev_lock` | https://github.com/treeverse/dvc.org/blob/main/content/docs/command-reference/import.md |
| S5 | `worktree`, `version_aware` remote options; `dvc dataset add --dc/--dvc/--url` | dvc 3.67.1 wheel from PyPI: `dvc/config_schema.py:126-128`, `dvc/commands/dataset.py` |
| S6 | DVC repositories moving to Treeverse/lakeFS | https://dvc.org/blog/dvc-joins-lakefs-your-questions-answered/ |
| S7 | MIT Albumentations ends at 2.0.8; AlbumentationsX is AGPL or commercial | https://albumentations.ai/blog/2025/01-albumentationsx-dual-licensing/ and https://albumentations.ai/docs/license/ |
| S8 | lakeFS docs describe Apache-2.0 (older docs version) | https://docs.lakefs.io/v0.50/understand/licensing.html |
| S9 | Kornia `AugmentationSequential` handles boxes and masks and records `_params` for replay | https://github.com/kornia/kornia/blob/main/docs/source/augmentation.container.rst |
| S10 | DataChain: local SQLite dataset DB, immutable versions, automatic dependencies | https://github.com/datachain-ai/datachain/blob/main/README.md and `docs/guide/datasets.md` |
| S11 | DataChain shared registry is a Studio (paid) feature | Third-party comparisons via web search; not confirmed by DataChain pricing |
| S12 | Oxen open-source server lacks S3 storage | https://github.com/oxen-ai/oxen/releases |
| S13 | Albumentations `save_applied_params` and `to_dict` | https://github.com/albumentations-team/albumentations/blob/main/_autodocs/api-reference/composition.md; confirmed in the 2.0.8 wheel |
