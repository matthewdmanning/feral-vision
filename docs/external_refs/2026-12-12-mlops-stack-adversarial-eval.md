# Adversarial evaluation: Hydra, DVC, MLflow and the run workflow

Date: 2026-12-12. Scope: research and recommendation only. No code changed.
This supersedes `2026-12-12-data-experiment-tracking-eval.md` in this folder.
That document assumed a generic `dvc.yaml` + `train.py` project. It did not
read this repository. Section 9 lists where it is wrong for this repository.

## 1. Verdict

- **DVC: revised.** This review said remove it. The later reassessment,
  `2026-12-12-data-versioning-augmentation-eval.md`, keeps DVC with different
  features and replaces this file's data-tracking advice (sections 5.2,
  6.2, and step 5 of section 8).
- **Keep Hydra.** Make it the only experiment control point. Today four
  other places also choose what a run does.
- **Keep MLflow.** Run one always-on, self-hosted MLflow server. Use it for
  experiments, trained models and dataset lineage. Today each run's MLflow
  store dies with its VM.
- **Add no pipeline framework.** Put one Hydra-driven launcher in front of
  the existing scripts. Every candidate framework adds a second config system.
- Result: three tools, one job each. Hydra configures. MLflow records runs,
  models and dataset identities. Terraform builds the VM (out of scope).
  Everything stays free, open source and portable off Google Cloud.

## 2. Requirements used as pass/fail tests

| ID | Requirement (from the user) |
| --- | --- |
| R1 | One workflow runs everything. It reports with minimal scripting. |
| R2 | One central control point customizes experiments. No script edits. |
| R3 | Each function is performed by exactly one package. |
| R4 | Free tools and sources beat paid ones. The project is a nonprofit. |
| R5 | Vendor lock-in is unacceptable. |
| R6 | Custom ML architectures must be easy to add, train, record and reload. |

Functions in scope: configuration, data tracking, experiment tracking,
model tracking, pipelines. Everything else is out of scope.

## 3. The system as built

Read from the repository on 2026-12-12.

| Function | Who actually does it today | Count |
| --- | --- | --- |
| Configuration | Hydra `conf/`; GCP Parameter Manager YAML (`training_image`, `dataset_artifact_prefix`, `source_annotation_generation`); Terraform variables (`run_id`, `mlflow_tracking_uri`, `max_run_duration_seconds`); env vars and Hydra overrides in `container_train.sh`; Cloud Build substitutions (`_DATASET_ARTIFACT_PREFIX`) | 5 |
| Data tracking | Custom GCS publisher + `dataset-artifact.json` (used in production); DVC `register.sh` (unused); `dvc_vm_environ/` DVC catalogue package (unused by training) | 3 |
| Experiment tracking | MLflow in a per-VM SQLite file; custom `export_mlflow_run` dumps it to GCS as JSON | 1 tool + custom replication |
| Model tracking | MLflow Registry in the per-VM SQLite file; `register_model.py` offline journal in `/tmp`; model-inspector `model_registry.json` (pretrained sources) | 3 |
| Pipelines | About 11 entrypoints: `acquire_data_subset.sh`, `publish_dataset_artifact.sh`, `materialize_detection_variant.sh`, `register.sh`, `dvc_vm_environ/workflow.sh`, `build_training_image.sh`, `check_training_image.sh`, `preflight.py`, `detection.sh`, `cloud_train.sh`, `log_run.py` | many |

Only experiment tracking passes R3 today.

## 4. Failure modes of the current system

Each item names the evidence. Severity: **H** blocks a requirement,
**M** costs time or trust, **L** is hygiene.

| # | Sev | Failure mode | Evidence |
| --- | --- | --- | --- |
| F1 | H | DVC tracks nothing. `.dvc/config` is empty. No remote is set. Git holds zero `.dvc` files. | `.dvc/config` (0 bytes); `git ls-files \| grep -c '\.dvc$'` = 0 |
| F2 | H | Data tracking has three mechanisms. Only the custom manifest reaches training. | `src/sightkit_learn/data/dataset_artifact.py`; `feral-vision/scripts/data/register.sh`; `dvc_vm_environ/workflow.py` (782 lines) |
| F3 | H | One dataset has two identities. DVC uses an MD5 `.dir` hash. The manifest uses SHA-256 plus GCS generations. Nothing links them. The docs list this link as open work. | `docs/agents/data.md`, "Remaining publication gaps" |
| F4 | M | DVC costs about 2,000 lines of code, tests and docs. It also needs its own uv workspace member and container image. | `dvc_vm_environ/`, `tests/test_dvc_registration.py`, `feral-vision/deploy/cloudbuild.dvc-image.yaml`, `dataset-publisher/Dockerfile` |
| F5 | M | `dvc` and `dvc-gs` are core dependencies of the released library. `uv sync --no-dev` installs them into the GPU image. Nothing there imports them. | `pyproject.toml` `[project].dependencies`; `Dockerfile.gcp:41` |
| F6 | H | Every run's MLflow store is an island. The default is `sqlite:////data/mlflow.db` on the disposable VM. Runs cannot be compared in one UI. Reporting needs custom re-import scripts. Fails R1. | `terraform/runs/detection/variables.tf:101-104`; `conf/tracking/mlflow.yaml` |
| F7 | M | Custom code replicates MLflow. `export_mlflow_run` copies run JSON, metric history, artifacts and models to GCS. | `feral-vision/scripts/runs/run_outputs.py:199-243` |
| F8 | H | Registered models do not survive. Registry rows live in the VM's SQLite file. `register_model.py` refuses SQLite and file URIs. It journals to `/tmp` instead, which the VM also loses. | `src/sightkit_learn/models/register_model.py` (`_mlflow_client`, `_OFFLINE_REGISTRY_PATH`) |
| F9 | M | `register_model.py` catches broad `Exception` to fall back to the journal. This breaks the project's error-handling rule. | `register_model.py` `_store_in_mlflow`, `_store_or_journal` |
| F10 | H | The dataset for a cloud run is chosen in Parameter Manager, not Hydra. So are the image and annotation generation. Fails R2. Parameter Manager exists only on Google Cloud. Fails R5. | `terraform/runs/detection/variables.tf:137-138`, `main.tf:19,114-124` |
| F11 | M | Docs say the runner adds no Hydra overrides. `container_train.sh` overrides `data.root` and `tracking.tracking_uri` from env vars. | `docs/agents/program-flow.md` vs `feral-vision/scripts/runs/container_train.sh` |
| F12 | M | Hydra is entered three ways. `trainer.main` and `log_run.py` use `@hydra.main`. `run_outputs.train` uses the compose API. Compose skips Hydra's run directory, `.hydra/overrides.yaml` and callbacks. | `trainer.py:460-472`, `log_run.py`, `run_outputs.py:150-168` |
| F13 | L | The resolved config is saved three times in three shapes. | `run_outputs.py` (`resolved-config.yaml`), `tracking.log_resolved_config` (`run_config/resolved_config.json`), `log_run.py` (flattened params) |
| F14 | M | Data lineage is silently optional. With no manifest, `log_dataset_lineage` returns without a warning. The run then has no data identity. | `src/sightkit_learn/training/tracking.py:67-76` |
| F15 | M | Lineage is a param plus a file, not an MLflow dataset. Runs cannot be searched with `datasets.digest`. | `tracking.py:87-91` |
| F16 | M | No single workflow. About 11 entrypoints run in a fixed order by hand. One is broken. It imports a missing publisher and writes YOLO where preflight needs COCO. Fails R1. | `docs/agents/data.md`; `materialize_detection_variant.sh` |
| F17 | M | A central MLflow server on a private VPC address is impossible today. Terraform accepts only HTTPS, SQLite or loopback HTTP URIs. | `variables.tf:108` |
| F18 | M | Custom architectures may not reload from MLflow. Models log as pickle with no `code_paths`. A class outside the installed `sightkit_learn` package will fail to load elsewhere. Fails R6 for project-local models. | `tracking.py:171-177`; MLflow dependency docs (S9) |
| F20 | H | Hydra configs are baked into the training image. Any config change needs a new image build and digest. Fails R2 in practice. | `Dockerfile.gcp:32` copies `feral-vision/conf/` |
| F21 | M | Cloud runs record no Git commit. The image has no `.git`, so MLflow cannot set `mlflow.source.git.commit`. | `Dockerfile.gcp:30-35` |
| F19 | L | DVC upkeep risk. The last release was 3.67.1 (2026-03-31). The repository is moving to the lakeFS organisation. | PyPI (S1); dvc.org (S12) |

## 5. Candidates and the quick filter

Versions are from PyPI JSON, read 2026-12-12. "Discard" means it fails a
hard requirement or plainly does not fit. Only survivors get deep analysis.

### 5.1 Configuration

| Candidate | Latest | Decision and reason |
| --- | --- | --- |
| Hydra (`hydra-core`) | 1.3.8, 2026-10-25, MIT | **Survivor.** Already in use with groups, schemas and `instantiate`. |
| hydra-zen | 0.17.2, MIT | Not a substitute. It is a layer on Hydra. Optional later. |
| jsonargparse | 4.54.0, MIT | **Survivor.** Class-path configs from type hints. Strong for custom models. |
| pydantic-settings | 2.16.4, MIT | Discard. No config groups or composition. |
| OmegaConf alone | 2.4.0 | Discard. Loses groups, CLI overrides and sweeps. |
| Fiddle | 0.3.1, Apache-2.0 | Discard. Python-only configs, pre-1.0, no YAML groups. |
| gin-config | 0.5.0, 2021 | Discard. Stale. |
| ml-collections | 1.1.0, 2025 | Discard. No group composition. |
| GCP Parameter Manager | n/a | Discard as an experiment control point. Google-only (R5). Second control point (R2). |
| DVC params / Hydra composition | n/a | Discard. A second composer for the same YAML (R3). |

### 5.2 Data tracking

The job is small. Freeze folders of images and annotations. Give each a
stable identity. Record which runs used it.

| Candidate | Latest | Decision and reason |
| --- | --- | --- |
| DVC | 3.67.1, Apache-2.0 | **Survivor** (the incumbent). |
| GCS manifest + MLflow dataset record | in repo + MLflow 3.18.1 | **Survivor.** The manifest is already the production record. |
| lakeFS | client 0.17.0 (PyPI lists BUSL-1.1) | Discard. Needs a server and a database. Overkill. |
| Oxen | `oxenai` 0.70.2 | Discard. Needs its own server or hosted hub. Server licence not verified. |
| Git LFS | n/a | Discard. Host storage quotas and bandwidth fees. No run link. |
| Hugging Face Hub datasets | `datasets` 5.2.0 | Discard. Hosted by one vendor (R5). |
| ClearML Data | 2.4.1 | Discard. Needs the ClearML server, licensed SSPL. |
| W&B Artifacts | 0.31.3 | Discard. Paid, closed SaaS (R4, R5). |
| Quilt | 8.1.0 | Discard. S3-first. GCS support not verified. |
| Delta Lake, Lance | 1.7.0, 15.0.0 | Discard. Table formats. Poor fit for image folders. |
| FiftyOne | 1.22.1 | Discard as a tracker. It is a viewer and curator. |

### 5.3 Experiment tracking

| Candidate | Latest | Decision and reason |
| --- | --- | --- |
| MLflow | 3.18.1, 2026-12-09, Apache-2.0 | **Survivor** (incumbent). |
| Trackio | 0.47.0, 2026-12-10 | **Survivor.** Free, local-first, self-hostable server. |
| TensorBoard | 2.22.0 | Discard. No run database, registry or dataset record. |
| Aim | 3.29.1, 2025-05-08 | Discard. No release in over 18 months. |
| ClearML | 2.4.1 | Discard. SSPL server with Mongo, Elasticsearch and Redis. |
| W&B, Comet | 0.31.3, 3.59.0 | Discard. Paid SaaS (R4, R5). |
| Neptune | n/a | Discard. Hosted service wound down. |
| DVCLive | 3.49.1 | Discard. Needs DVC. Its UI is DVC Studio or an editor plug-in. |

### 5.4 Model tracking

| Candidate | Decision and reason |
| --- | --- |
| MLflow Model Registry | **Survivor.** Versions, aliases (`models:/name@champion`), run links. |
| Hugging Face Hub | Discard. Single vendor host (R5). |
| W&B / ClearML registry | Discard. Same reasons as 5.3. |
| Plain GCS folders | Discard. No versions, aliases or run links. Rebuilds a registry by hand. |
| Trackio | Discard. Has no model registry. |

### 5.5 Pipelines

| Candidate | Latest | Decision and reason |
| --- | --- | --- |
| One Hydra-driven launcher over the existing scripts | n/a | **Survivor.** No new package. |
| Prefect | 3.9.8, Apache-2.0 | **Survivor.** Python flows, retries, optional self-hosted server. |
| Snakemake | 9.27.2, MIT | **Survivor.** File-target DAG. |
| DVC pipelines (`dvc.yaml`) | 3.67.1 | Discard. No `dvc.yaml` exists. Ties pipelines to the tool being removed. |
| Dagster | 1.13.33 | Discard. Heavy asset platform for one linear run. |
| Kedro | 1.9.0 | Discard. Forces a project restructure and its own config loader. |
| ZenML | 0.99.0 | Discard. Server plus its own stack and config model. |
| Metaflow | 2.19.41 | Discard. Cloud mode wants AWS or Kubernetes. |
| Flyte, Kubeflow | 2.17.0, 2.18.3 | Discard. Kubernetes only. |
| Hamilton | 1.90.0 | Discard. In-process dataflow, not a run workflow. |

## 6. Deep analysis of survivors

### 6.1 Configuration: Hydra vs jsonargparse

| Criterion | Hydra | jsonargparse |
| --- | --- | --- |
| Config groups and defaults lists | Native | Partial. Multiple config files, no group defaults |
| Custom architecture | Easy. `_target_` plus kwargs. Nested `_target_` builds backbone, neck and head recursively (S5) | Easy. `class_path` and `init_args` from type hints |
| Sweeps | Native multirun and sweeper plug-ins | None. Needs a separate tool |
| Lifecycle hooks | Callbacks: `on_job_start`, `on_job_end` (S6) | None |
| Migration cost here | Zero | Rewrite all `conf/` and `config/schema.py` |
| Upkeep | 1.3.x patch releases continue | Frequent releases |

Hydra failure modes that matter here:

- Patch-only 1.3 line. No 1.4 yet. Low risk; it works.
- `_target_` executes any import path. Current Hydra docs add an execution
  allow-list. Check whether the pinned 1.3.3 has it before relying on it.
- Composition is easy to bypass (F12). Fix by using one entry style.

Custom architecture check (R6), traced through this code:
`conf/model/*.yaml` sets `architecture.location` and `kwargs`.
`register_model._build_local` imports the class and calls `instantiate`.
Nested `_target_` entries inside `kwargs` are built recursively. Adding a
model is one Python class and one YAML file. No script edits. **Pass.**

**Pick: Hydra.** jsonargparse is equally good for one model class. It loses
on groups, sweeps and migration cost.

### 6.2 Data tracking: DVC vs manifest + MLflow dataset record

| Criterion | DVC | Manifest + MLflow |
| --- | --- | --- |
| Used by training today | No. GPU path never runs DVC | Yes. Preflight and training pin its SHA-256 |
| Immutability | Content cache; remote objects can still be deleted | GCS `if_generation_match=0` plus object retention lock |
| Identity | MD5 `.dir` hash | SHA-256 per file plus GCS generation |
| Run link | Manual. Read `.dvc` and tag the run | `mlflow.log_input` dataset entity; searchable by `datasets.digest` (S7, S8) |
| Deduplication across versions | Yes. Content-addressed | No. Each artifact is a full copy |
| Local checkout | `dvc pull` | `gcloud storage cp -r` of the prefix; manifest verifies |
| Extra parts | Git coupling, cache, remote config, own image | None beyond what exists |
| Portability (R5) | Many remotes | Manifest is plain JSON. Paths are plain objects. Any bucket works |

DVC failure modes for this job:

- It needs Git commits of `.dvc` files to mean anything. Cloud Build
  publication has no Git checkout of them (F3).
- Two hash schemes for one dataset (F3).
- The catalogue wrapper (`dvc_vm_environ`) reimplements registry features
  DVC lacks: IDs, provenance and duplicate rejection. That is a sign of
  poor fit.
- Slowing releases and an ownership move (F19).

Manifest + MLflow failure modes:

- No deduplication. Cost grows with copies. Check bucket size before deciding.
- `MetaDataset` digests hash metadata only, not content (S7). Put the
  manifest SHA-256 into the dataset's name or source URI. Or log the
  manifest file list as a pandas dataset so MLflow hashes it. Test that the
  digest is stable for the same manifest.
- Provenance fields from `dvc_vm_environ` (origin, source refs, lineage ref)
  must move into the manifest's top-level keys. The publisher already
  accepts arbitrary keys except `files`.
- The publisher is project code, about 60 lines. It is storage plumbing, not
  a second tracking package.

**Pick: manifest + MLflow.** Data identity then lives where runs already
look for it. DVC's one real advantage is deduplication. That matters only
if variant counts grow large.

### 6.3 Experiment tracking: MLflow vs Trackio

| Criterion | MLflow | Trackio |
| --- | --- | --- |
| Licence and cost | Apache-2.0, free | Free; licence not checked |
| Self-hosting | `mlflow server`, SQLite or Postgres, artifacts to any bucket (S3) | Self-hosted server with write token (S4) |
| Model registry | Yes, with aliases | No |
| Dataset entity | Yes (`log_input`) | No |
| Run comparison UI | Yes, across experiments | Yes |
| Lock-in | None. Server and stores are yours | Default sync targets Hugging Face Spaces. Self-host avoids it |
| Maturity | Large, very active | 0.x, young |

Trackio would need a second package for models and datasets. That adds
packages and breaks R3. MLflow covers three functions with one tool.

MLflow failure modes:

- Heavy install. Use `mlflow-skinny` where only the client is needed.
- SQLite backend serialises writes. Fine for one GPU VM at a time.
  Parallel sweeps need Postgres (S3).
- A central server is a single point of failure. Preflight already probes
  artifact writes. Add a server health probe there.
- The server must be secured. Use `--app-name basic-auth` (S10) or keep it on
  the private network with an SSH tunnel for people.

**Pick: MLflow, as one always-on server.** Fixes F6, F7, F8 and F15.

Hosting option, free: Google Cloud's Always Free tier includes one e2-micro
VM and 30 GB of standard disk in us-west1, us-central1 or us-east1 (S11).
Run `mlflow server --backend-store-uri sqlite:////mnt/disk/mlflow.db
--artifacts-destination gs://BUCKET/mlflow` there (S2). It is a plain VM
and a plain bucket, so it moves anywhere. **Unverified:** whether 1 GB RAM
serves the MLflow 3 UI well. Test it first. The fallback is a slightly
larger VM, at a small monthly cost.

### 6.4 Model tracking: MLflow Registry

Only survivor. Fix its failure modes:

- Registry rows must live on the central server (F8). Then delete the
  `/tmp` journal and its broad `except` (F9).
- Custom architectures (R6, F18). Pickled models need their class
  importable at load time. MLflow copies extra code only with `code_paths`
  (S9). Two clean options:
  1. Keep every custom architecture inside the installed `sightkit_learn`
     package. Pickle then reloads anywhere the package is installed.
  2. Add `tracking.code_paths` to the Hydra schema and pass it to
     `log_model`. This suits project-local experiments.
  The `pt2` format avoids pickle but needs tensor input examples. Models
  with dict outputs, such as Ultralytics, may not export. Keep pickle as
  the default.
- `model_registry.json` from the model-inspector is a catalogue of
  pretrained sources, used before training. It is not a trained-model
  registry. Leave it, but do not call it model tracking.

### 6.5 Pipelines: launcher vs Prefect vs Snakemake

| Criterion | Hydra launcher | Prefect | Snakemake |
| --- | --- | --- | --- |
| New package | None | Yes | Yes |
| Second config system | No. Reads the Hydra config | Yes. Flow parameters | Yes. Its own `config.yaml` |
| Retries and resume | Per step: "skip if output exists" checks | Built-in | Built-in, by file targets |
| UI | MLflow covers run results | Optional server | None by default |
| Fit for one run = one VM | Good | Good, but heavier | Awkward. VM work is not a file target |

The real pipeline is linear: publish dataset if absent → build image if
absent → preflight → apply saved plan → train → report. Each step already
exists as a script. A framework adds a second parameter surface, which
breaks R2 and R3.

**Pick: one launcher.** For example `uv run feral-vision-run
runs=detection data=coco_animals_augmented`. It composes Hydra once. It
renders the Terraform variables from that config. It runs the existing
steps in order and skips finished ones. It uploads the resolved config with the
run inputs, so config changes need no image rebuild (F20). It passes the Git
commit as a run tag (F21). It ends by printing the MLflow run URL. Revisit Prefect only if runs need scheduling or fan-out.

## 7. How the recommended stack fits together

| Function | Owner | Notes |
| --- | --- | --- |
| Configuration | Hydra | Adds a `deploy` group: dataset artifact URI and SHA-256, image digest, run ID, time limit, tracking URI. Terraform receives these as variables. |
| Data storage | GCS objects with retention | Plumbing, not tracking. |
| Data tracking | MLflow dataset entities | Digest tied to the manifest SHA-256. Provenance lives in the manifest. |
| Experiment tracking | MLflow server | One store for all runs. |
| Model tracking | MLflow Registry | Same server. Aliases select models for inference. |
| Pipelines | Hydra launcher + existing scripts | One entrypoint. |
| Infrastructure | Terraform (out of scope) | Owns resources, not experiment choices. |

Join keys: the MLflow run holds the resolved Hydra config, the Git commit,
the dataset digest, and the registered model version.
One run page answers "what, on which data, with which code, giving which
model". Reports come from the MLflow compare view or `mlflow.search_runs`.

Lock-in check (R5): Hydra, MLflow and the manifest are portable. MLflow
artifact stores accept S3, Azure, GCS or local disks. Removing Parameter
Manager removes the only Google-only experiment setting.

## 8. Migration order

Each step stands alone and can be tested alone.

1. Stand up the MLflow server. Allow a private `http://` URI in
   `variables.tf` (F17). Add a server probe to preflight.
2. Point `conf/tracking/mlflow.yaml` and Terraform at the server. Remove
   `export_mlflow_run` once one run lands there. Keep console log export.
3. Remove the `/tmp` registry journal and its broad `except`.
4. Log the dataset with `mlflow.log_input`. Fail when lineage is missing
   on cloud runs (F14, F15). Test digest stability.
5. Move provenance fields into the manifest. Delete `dvc_vm_environ/`,
   `register.sh`, the DVC image files, `.dvc/` and the DVC dependencies.
6. Add the Hydra `deploy` group. Render Terraform variables from it. Retire
   the Parameter Manager run parameter. Remove env-var overrides in
   `container_train.sh` (F10, F11).
7. Use one Hydra entry style. Drop `log_run.py`. Save the config once (F12, F13).
8. Add the launcher. Ship the resolved config with the run inputs, not in
   the image. Tag runs with the Git commit. Fix or delete
   `materialize_detection_variant.sh` (F16, F20, F21).
9. Add `tracking.code_paths`, or keep custom models in the package (F18).

## 9. Where the earlier evaluation fails for this repository

- It plans `dvc.yaml` stages and `dvc repro`. This repository has neither.
  Training never runs DVC.
- It routes Hydra through `dvc exp run -S` and drops `@hydra.main`. That
  adds a second config composer (R3). Its own sources say it cannot
  reproduce past runs.
- Its top score for "one-command reproduce" assumes DVC on the training
  path. That is false here.
- It scores self-hosting as a SQLite file. It misses that the file dies
  with each VM (F6).
- It names `feral_segmentor` and `train.py`. Neither exists here.

## 10. Decisions that belong to the owner

1. Should Hydra hold the values that select a cloud run? This contradicts
   the current rule in `docs/agents/configuration.md`. It is needed for R2.
2. Is an always-on MLflow VM acceptable? Free tier first; small fee if too slow.
3. Is losing DVC deduplication acceptable? It costs storage per variant.

## 11. Sources

| # | Claim | Source |
| --- | --- | --- |
| S1 | Package versions, dates and listed licences | PyPI JSON API, `https://pypi.org/pypi/<name>/json`, read 2026-12-12 |
| S2 | `--artifacts-destination` proxies artifacts to a remote bucket | https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/ |
| S3 | SQLite is the default; use PostgreSQL or MySQL for high concurrency | same |
| S4 | Trackio local SQLite per project; self-hosted server with write token; Space wins over server URL | https://github.com/gradio-app/trackio/blob/main/docs/source/track.md |
| S5 | Hydra recursive `instantiate`, `_partial_`, execution allow-list | https://hydra.cc/docs/advanced/instantiate_objects/overview/ |
| S6 | Hydra callback hooks | https://hydra.cc/docs/experimental/callbacks/ |
| S7 | `MetaDataset` digest uses metadata only | https://mlflow.org/docs/latest/ml/dataset/ |
| S8 | Search runs by `datasets.digest` | https://mlflow.org/docs/latest/ml/search/search-runs/ |
| S9 | `code_paths` and `infer_code_paths` limits; `pt2` format needs tensor inputs | https://mlflow.org/docs/latest/ml/model/dependencies/ and https://mlflow.org/docs/latest/ml/tracking/pickle-free-models/ |
| S10 | `mlflow server --app-name basic-auth` | https://mlflow.org/docs/latest/self-hosting/security/basic-http-auth/ |
| S11 | Always Free e2-micro and 30 GB standard disk in three US regions | https://cloud.google.com/free/docs/compute-getting-started |
| S12 | DVC repositories moving to the Treeverse organisation | https://dvc.org/blog/dvc-joins-lakefs-your-questions-answered/ |

Not verified: Trackio and Oxen server licences; Quilt GCS support; whether
Hydra 1.3.3 has the execution allow-list; e2-micro capacity for MLflow 3.
